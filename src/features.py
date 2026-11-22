
import numpy as np
import pandas as pd

LABEL = "Machine failure"

BASE_FEATURES = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]

ENGINEERED_FEATURES = [
    "Mechanical_power_W",
    "Temperature_difference_K",
    "Wear_torque_interaction",
]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw machine measurements for AutoGluon."""

    df = df.copy()

    # Earlier UCI-loading scripts saved simplified
    # column names. Support those and unit-suffixed names.
    rename = {}

    for feature in BASE_FEATURES:
        matching = [
            c for c in df.columns
            if c == feature or c.startswith(feature + " [")
        ]

        if len(matching) != 1:
            raise ValueError(
                f"Expected exactly one column for {feature}; "
                f"found {matching}"
            )

        rename[matching[0]] = feature

    air = next(k for k in rename if k.startswith("Air temperature"))
    process = next(k for k in rename if k.startswith("Process temperature"))
    rpm = next(k for k in rename if k.startswith("Rotational speed"))
    torque = next(k for k in rename if k.startswith("Torque"))
    wear = next(k for k in rename if k.startswith("Tool wear"))

    df["Mechanical_power_W"] = (
        2 * np.pi * df[rpm] * df[torque] / 60
    )

    df["Temperature_difference_K"] = (
        df[process] - df[air]
    )

    df["Wear_torque_interaction"] = (
        df[wear] * df[torque]
    )

    original_columns = [
        next(k for k, v in rename.items() if v == f)
        for f in BASE_FEATURES
    ]
    return df[original_columns + ENGINEERED_FEATURES]
