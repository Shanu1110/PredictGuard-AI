
import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from autogluon.tabular import TabularPredictor

from api.main import app
from src.features import prepare_features


ROOT = Path(__file__).resolve().parents[1]

MACHINE = {
    "machine_id": "REGRESSION-001",
    "type": "L",
    "air_temperature": 298.1,
    "process_temperature": 308.6,
    "rotational_speed": 1350.0,
    "torque": 52.0,
    "tool_wear": 210.0,
}


def test_api_matches_direct_autogluon():
    with (
        ROOT / "reports" / "model_manifest.json"
    ).open(encoding="utf-8") as f:
        manifest = json.load(f)

    predictor = TabularPredictor.load(
        str(
            ROOT / "models"
            / "hpo_experiments"
            / "tuned"
        )
    )

    # Use the saved model's training names; prepare_features preserves them.
    raw = pd.DataFrame([{
        "Type": MACHINE["type"],
        "Air temperature":
            MACHINE["air_temperature"],
        "Process temperature":
            MACHINE["process_temperature"],
        "Rotational speed":
            MACHINE["rotational_speed"],
        "Torque": MACHINE["torque"],
        "Tool wear": MACHINE["tool_wear"],
    }])

    features = prepare_features(raw)
    features = features[manifest["features"]]

    expected_probability = float(
        predictor.predict_proba(
            features,
            model=manifest["model"],
        )[1].iloc[0]
    )

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=MACHINE,
        )

    assert response.status_code == 200

    actual = response.json()

    assert actual["failure_probability"] == (
        pytest.approx(
            expected_probability,
            abs=1e-6,
        )
    )

    assert actual["predicted_failure"] == (
        expected_probability
        > manifest["threshold"]
    )

    assert actual["model_version"] == (
        manifest["version"]
    )
