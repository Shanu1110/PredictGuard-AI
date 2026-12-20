"""Model-independent boundary checks for the public prediction API."""
import pytest
from pydantic import ValidationError
from api.schemas import BatchPredictionRequest, MachineInput, PredictionResponse

ROW = dict(machine_id="CNC-104", type="L", air_temperature=298.1,
           process_temperature=308.6, rotational_speed=1350, torque=52, tool_wear=210)


@pytest.mark.parametrize("field,value", [
    ("type", "X"), ("machine_id", ""), ("air_temperature", 199),
    ("process_temperature", 501), ("rotational_speed", 0),
    ("torque", -1), ("tool_wear", -1)])
def test_reject_invalid_input(field, value):
    with pytest.raises(ValidationError):
        MachineInput(**{**ROW, field: value})


def test_batch_boundaries():
    for size in (1, 100):
        assert len(BatchPredictionRequest(machines=[ROW] * size).machines) == size
    for size in (0, 101):
        with pytest.raises(ValidationError):
            BatchPredictionRequest(machines=[ROW] * size)


def test_invalid_probability():
    with pytest.raises(ValidationError, match="failure_probability"):
        PredictionResponse(machine_id="CNC-104", failure_probability=1.1,
                           predicted_failure=True, risk_level="high",
                           decision_threshold=0.5, model_version="fixture")
