
import json
import logging

import pandas as pd
from autogluon.tabular import TabularPredictor

from api.config import Settings
from api.schemas import (
    MachineInput,
    PredictionResponse,
)
from src.features import prepare_features


logger = logging.getLogger("predictguard.model")


class PredictionService:
    def __init__(self, settings: Settings):
        self.settings = settings

        if not settings.manifest_path.is_file():
            raise FileNotFoundError(
                "Model manifest not found"
            )

        if not settings.model_dir.is_dir():
            raise FileNotFoundError(
                "Model directory not found"
            )

        with settings.manifest_path.open(
            encoding="utf-8"
        ) as file:
            self.manifest = json.load(file)

        self.predictor = TabularPredictor.load(
            str(settings.model_dir)
        )

        self.model_name = self.manifest["model"]
        self.threshold = float(
            self.manifest["threshold"]
        )
        self.version = self.manifest["version"]
        self.expected_features = list(
            self.manifest["features"]
        )

        if self.model_name not in self.predictor.model_names():
            raise RuntimeError(
                "Configured model unavailable"
            )

        if self.predictor.positive_class != 1:
            raise RuntimeError(
                "Unexpected model positive class"
            )

        if not 0 <= self.threshold <= 1:
            raise RuntimeError(
                "Invalid decision threshold"
            )

        if list(self.predictor.original_features) != (
            self.expected_features
        ):
            raise RuntimeError(
                "Model feature schema differs "
                "from the manifest"
            )

        logger.info(
            "model_loaded version=%s model=%s",
            self.version,
            self.model_name,
        )

    @staticmethod
    def to_dataframe(
        machines: list[MachineInput],
    ) -> pd.DataFrame:
        # Match the saved model's training names; prepare_features preserves them.
        return pd.DataFrame([
            {
                "Type": machine.type,
                "Air temperature":
                    machine.air_temperature,
                "Process temperature":
                    machine.process_temperature,
                "Rotational speed":
                    machine.rotational_speed,
                "Torque": machine.torque,
                "Tool wear":
                    machine.tool_wear,
            }
            for machine in machines
        ])

    def predict_batch(
        self,
        machines: list[MachineInput],
    ) -> list[PredictionResponse]:

        if not machines:
            raise ValueError("Empty prediction batch")

        if len(machines) > self.settings.max_batch_size:
            raise ValueError(
                "Batch exceeds configured limit"
            )

        raw_df = self.to_dataframe(machines)
        features = prepare_features(raw_df)

        if set(features.columns) != set(
            self.expected_features
        ):
            raise RuntimeError(
                "Inference feature schema mismatch"
            )

        features = features[self.expected_features]

        probabilities = self.predictor.predict_proba(
            features,
            model=self.model_name,
        )[1].to_numpy()

        if len(probabilities) != len(machines):
            raise RuntimeError(
                "Unexpected prediction count"
            )

        responses = []

        for machine, probability in zip(
            machines, probabilities
        ):
            probability = float(probability)

            if not 0 <= probability <= 1:
                raise RuntimeError(
                    "Invalid prediction probability"
                )

            predicted_failure = (
                probability > self.threshold
            )

            if predicted_failure:
                risk_level = "HIGH"
            elif probability > self.threshold * 0.5:
                risk_level = "MODERATE"
            else:
                risk_level = "LOW"

            responses.append(
                PredictionResponse(
                    machine_id=machine.machine_id,
                    failure_probability=probability,
                    predicted_failure=predicted_failure,
                    risk_level=risk_level,
                    decision_threshold=self.threshold,
                    model_version=self.version,
                )
            )

        return responses
