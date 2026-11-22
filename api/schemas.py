
from typing import Literal

from pydantic import BaseModel, Field


class MachineInput(BaseModel):
    machine_id: str = Field(
        min_length=1,
        max_length=64,
        examples=["CNC-104"],
    )

    type: Literal["L", "M", "H"]

    air_temperature: float = Field(
        ge=200, le=500, examples=[298.1]
    )

    process_temperature: float = Field(
        ge=200, le=500, examples=[308.6]
    )

    rotational_speed: float = Field(
        gt=0, le=10000, examples=[1350]
    )

    torque: float = Field(
        ge=0, le=1000, examples=[52.0]
    )

    tool_wear: float = Field(
        ge=0, le=100000, examples=[210]
    )


class PredictionResponse(BaseModel):
    machine_id: str
    failure_probability: float = Field(ge=0, le=1)
    predicted_failure: bool
    risk_level: str
    decision_threshold: float
    model_version: str


class BatchPredictionRequest(BaseModel):
    machines: list[MachineInput] = Field(
        min_length=1,
        max_length=100,
    )


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    total_machines: int
    predicted_failures: int
