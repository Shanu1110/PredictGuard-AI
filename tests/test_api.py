
import pytest
from fastapi.testclient import TestClient

from api.main import app


VALID_MACHINE = {
    "machine_id": "TEST-001",
    "type": "L",
    "air_temperature": 298.1,
    "process_temperature": 308.6,
    "rotational_speed": 1350,
    "torque": 52,
    "tool_wear": 210,
}


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_readiness(client):
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True
    assert response.json()["status"] == "ready"


def test_single_prediction(client):
    response = client.post(
        "/predict",
        json=VALID_MACHINE,
    )

    assert response.status_code == 200

    result = response.json()

    assert result["machine_id"] == "TEST-001"
    assert 0 <= result["failure_probability"] <= 1
    assert isinstance(
        result["predicted_failure"], bool
    )
    assert result["decision_threshold"] == 0.5


def test_request_id(client):
    response = client.post(
        "/predict",
        json=VALID_MACHINE,
    )

    assert response.status_code == 200
    assert "X-Request-ID" in response.headers
    assert len(response.headers["X-Request-ID"]) > 0


def test_invalid_rotational_speed(client):
    machine = {
        **VALID_MACHINE,
        "rotational_speed": -100,
    }

    response = client.post(
        "/predict",
        json=machine,
    )

    assert response.status_code == 422


def test_invalid_machine_type(client):
    machine = {
        **VALID_MACHINE,
        "type": "UNKNOWN",
    }

    response = client.post(
        "/predict",
        json=machine,
    )

    assert response.status_code == 422


def test_batch_prediction(client):
    machines = [
        VALID_MACHINE,
        {
            **VALID_MACHINE,
            "machine_id": "TEST-002",
        },
    ]

    response = client.post(
        "/predict/batch",
        json={"machines": machines},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total_machines"] == 2
    assert len(result["predictions"]) == 2


def test_empty_batch(client):
    response = client.post(
        "/predict/batch",
        json={"machines": []},
    )

    assert response.status_code == 422


def test_batch_limit(client):
    machines = [VALID_MACHINE] * 101

    response = client.post(
        "/predict/batch",
        json={"machines": machines},
    )

    assert response.status_code == 422


def test_prediction_is_deterministic(client):
    first = client.post(
        "/predict",
        json=VALID_MACHINE,
    )
    second = client.post(
        "/predict",
        json=VALID_MACHINE,
    )

    assert first.status_code == 200
    assert second.status_code == 200

    first_prediction = first.json()
    second_prediction = second.json()

    assert (
        first_prediction["failure_probability"]
        == second_prediction["failure_probability"]
    )
    assert (
        first_prediction["predicted_failure"]
        == second_prediction["predicted_failure"]
    )
