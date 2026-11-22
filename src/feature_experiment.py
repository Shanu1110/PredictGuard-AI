
from pathlib import Path

import numpy as np
import pandas as pd

from autogluon.tabular import TabularPredictor
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
LABEL = "Machine failure"

REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models" / "feature_experiments"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "data" / "machine_data.csv")


# Resolve dataset columns, including optional unit suffixes.
def find_col(prefix):
    matches = [
        col for col in df.columns
        if col.lower().startswith(prefix.lower())
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one column starting with {prefix}: "
            f"found {matches}"
        )
    return matches[0]


AIR = find_col("Air temperature")
PROCESS = find_col("Process temperature")
RPM = find_col("Rotational speed")
TORQUE = find_col("Torque")
WEAR = find_col("Tool wear")

ORIGINAL_FEATURES = [
    "Type", AIR, PROCESS, RPM, TORQUE, WEAR
]


# 1. Engineer new features.
def add_engineered_features(data):
    data = data.copy()

    data["Mechanical_power_W"] = (
        2 * np.pi * data[RPM] * data[TORQUE] / 60
    )

    data["Temperature_difference_K"] = (
        data[PROCESS] - data[AIR]
    )

    data["Wear_torque_interaction"] = (
        data[WEAR] * data[TORQUE]
    )

    return data


engineered = add_engineered_features(df)

ENGINEERED_FEATURES = ORIGINAL_FEATURES + [
    "Mechanical_power_W",
    "Temperature_difference_K",
    "Wear_torque_interaction",
]

EXPERIMENTS = {
    "baseline": ORIGINAL_FEATURES,
    "engineered": ENGINEERED_FEATURES,
    "engineered_no_type": [
        col for col in ENGINEERED_FEATURES
        if col != "Type"
    ],
}


# 2. Reserve the final test set.
# Match the original baseline's outer split.
development, _ = train_test_split(
    engineered,
    test_size=0.20,
    random_state=42,
    stratify=engineered[LABEL],
)


# 3. Repeated train/validation experiments.
SEEDS = [11, 21, 31]
results = []

for seed in SEEDS:
    train_df, val_df = train_test_split(
        development,
        test_size=0.25,
        random_state=seed,
        stratify=development[LABEL],
    )

    for experiment_name, features in EXPERIMENTS.items():
        print(
            f"\nTraining {experiment_name} "
            f"with split seed {seed}"
        )

        train_data = train_df[features + [LABEL]]
        val_data = val_df[features + [LABEL]]

        model_path = (
            MODEL_DIR / f"{experiment_name}_seed_{seed}"
        )

        predictor = TabularPredictor(
            label=LABEL,
            problem_type="binary",
            eval_metric="average_precision",
            path=str(model_path),
        ).fit(
            train_data=train_data,
            tuning_data=val_data,
            hyperparameters={"GBM": {}},
            fit_weighted_ensemble=False,
            calibrate_decision_threshold=False,
            num_cpus=2,
            num_gpus=0,
            time_limit=60,
        )

        probabilities = predictor.predict_proba(
            val_data.drop(columns=[LABEL])
        )[1]

        ap = average_precision_score(
            val_data[LABEL],
            probabilities,
        )

        results.append({
            "seed": seed,
            "experiment": experiment_name,
            "average_precision": ap,
            "model": predictor.model_best,
        })

        print(f"Validation AP: {ap:.4f}")


# 4. Save experiment-level results.
result_df = pd.DataFrame(results)

result_df.to_csv(
    REPORT_DIR / "feature_experiment_results.csv",
    index=False,
)

print("\nALL EXPERIMENT RESULTS")
print(result_df.to_string(index=False))


# 5. Compare performance across splits.
summary = (
    result_df.groupby("experiment")["average_precision"]
    .agg(["mean", "std", "min", "max"])
    .sort_values("mean", ascending=False)
)

print("\nSUMMARY")
print(summary.to_string())

summary.to_csv(
    REPORT_DIR / "feature_experiment_summary.csv"
)


# 6. Compare paired scores against baseline.
pivot = result_df.pivot(
    index="seed",
    columns="experiment",
    values="average_precision",
)

for experiment in [
    "engineered",
    "engineered_no_type",
]:
    deltas = pivot[experiment] - pivot["baseline"]

    print(f"\n{experiment} vs baseline:")
    print("AP changes per split:", deltas.round(4).tolist())
    print("Mean AP improvement:", round(deltas.mean(), 4))
    print(
        "Splits improved:",
        int((deltas > 0).sum()),
        "of",
        len(deltas),
    )

print("\nFeature experiment completed.")
