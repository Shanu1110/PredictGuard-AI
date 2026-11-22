
from pathlib import Path
import json

import numpy as np
import pandas as pd

from autogluon.tabular import TabularPredictor
from autogluon.common import space
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]
LABEL = "Machine failure"

MODEL_DIR = ROOT / "models" / "hpo_experiments"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# STEP 1: Load data
df = pd.read_csv(ROOT / "data" / "machine_data.csv")


# STEP 2: Create engineered features
def find_col(prefix):
    matches = [
        c for c in df.columns
        if c.lower().startswith(prefix.lower())
    ]
    if len(matches) != 1:
        raise ValueError(f"Unexpected columns: {matches}")
    return matches[0]


air = find_col("Air temperature")
process = find_col("Process temperature")
rpm = find_col("Rotational speed")
torque = find_col("Torque")
wear = find_col("Tool wear")

df["Mechanical_power_W"] = (
    2 * np.pi * df[rpm] * df[torque] / 60
)

df["Temperature_difference_K"] = (
    df[process] - df[air]
)

df["Wear_torque_interaction"] = (
    df[wear] * df[torque]
)


# STEP 3: Split data correctly
# 20% is reserved as the final test set.
development, _ = train_test_split(
    df,
    test_size=0.20,
    stratify=df[LABEL],
    random_state=42,
)

# Same split as seed 11 from Lesson 5.
train_df, comparison_df = train_test_split(
    development,
    test_size=0.25,
    stratify=development[LABEL],
    random_state=11,
)

print("Training rows:", len(train_df))
print("Comparison rows:", len(comparison_df))


# STEP 4: Define experiments
experiments = {
    "untuned": {
        "GBM": {}
    },
    "tuned": {
        "GBM": {
            "learning_rate": space.Real(
                0.01, 0.15, log=True
            ),
            "num_leaves": space.Int(15, 63),
            "min_data_in_leaf": space.Int(10, 80),
        }
    },
}

results = []

for name, hyperparameters in experiments.items():

    print(f"\n========== {name.upper()} ==========")

    path = MODEL_DIR / name

    # Avoid accidentally overwriting existing models
    if path.exists():
        raise FileExistsError(
            f"{path} already exists. "
            "Choose a fresh experiment directory."
        )

    predictor = TabularPredictor(
        label=LABEL,
        problem_type="binary",
        eval_metric="average_precision",
        path=str(path),
    )

    fit_options = {
        "train_data": train_df,
        "hyperparameters": hyperparameters,
        "fit_weighted_ensemble": False,
        "calibrate_decision_threshold": False,
        "num_cpus": 2,
        "num_gpus": 0,
        "time_limit": 240,
    }

    # AutoGluon will create an internal holdout
    # from train_df. comparison_df stays unseen.
    if name == "tuned":
        fit_options["hyperparameter_tune_kwargs"] = {
            "num_trials": 8,
            "scheduler": "local",
            "searcher": "random",
        }

    predictor.fit(**fit_options)

    # STEP 5: Evaluate on independent
    # development comparison rows
    X_val = comparison_df.drop(columns=[LABEL])
    y_val = comparison_df[LABEL]

    probabilities = predictor.predict_proba(X_val)[1]
    predictions = (probabilities > 0.50).astype(int)

    results.append({
        "experiment": name,
        "best_model": predictor.model_best,
        "average_precision": average_precision_score(
            y_val, probabilities
        ),
        "precision_at_05": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall_at_05": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1_at_05": f1_score(
            y_val, predictions, zero_division=0
        ),
    })

    leaderboard = predictor.leaderboard()
    leaderboard.to_csv(
        REPORT_DIR / f"hpo_{name}_leaderboard.csv",
        index=False,
    )

    print("\nMODEL LEADERBOARD:")
    print(leaderboard.to_string(index=False))


# STEP 6: Compare experiments
comparison = pd.DataFrame(results)

print("\n========== FINAL COMPARISON ==========")
print(comparison.to_string(index=False))

comparison.to_csv(
    REPORT_DIR / "hpo_comparison.csv",
    index=False,
)

print("\nExperiment completed.")
print("Reports saved in:", REPORT_DIR)
