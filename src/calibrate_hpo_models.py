
from pathlib import Path

import pandas as pd
import numpy as np

from autogluon.tabular import TabularPredictor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
LABEL = "Machine failure"

MODEL_DIR = ROOT / "models" / "hpo_experiments"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# 1. Reconstruct engineered features exactly
# as in Lesson 6.
df = pd.read_csv(ROOT / "data" / "machine_data.csv")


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

df["Temperature_difference_K"] = df[process] - df[air]

df["Wear_torque_interaction"] = df[wear] * df[torque]


# 2. Recreate the same development comparison split
development, _ = train_test_split(
    df,
    test_size=0.20,
    stratify=df[LABEL],
    random_state=42,
)

_, comparison = train_test_split(
    development,
    test_size=0.25,
    stratify=development[LABEL],
    random_state=11,
)

X = comparison.drop(columns=[LABEL])
y = comparison[LABEL]

results = []


# 3. Evaluate both saved predictors
for experiment in ["untuned", "tuned"]:
    print(f"\n{'=' * 60}")
    print(f"EXPERIMENT: {experiment.upper()}")

    predictor = TabularPredictor.load(
        str(MODEL_DIR / experiment)
    )

    model_name = predictor.model_best

    # Confirm we are working with the intended model.
    print("Best model:", model_name)
    print("Positive class:", predictor.positive_class)

    assert predictor.positive_class == 1

    probabilities = predictor.predict_proba(X)[1]

    print("\nPROBABILITY STATISTICS")
    print(probabilities.describe())

    print("\nHighest predicted probability:",
          float(probabilities.max()))

    # 4. Calibrate using AutoGluon's internal
    # validation data, not our comparison set.
    calibrated_t = predictor.calibrate_decision_threshold(
        data=None,
        metric="f1",
        model=model_name,
        verbose=False,
    )

    print("\nAutoGluon F1 threshold:", calibrated_t)

    # 5. Compare standard and calibrated predictions
    for threshold_name, threshold in [
        ("default_0.50", 0.50),
        ("calibrated_f1", float(calibrated_t)),
    ]:

        predictions = predictor.predict(
            X,
            model=model_name,
            decision_threshold=threshold,
        )

        tn, fp, fn, tp = confusion_matrix(
            y, predictions, labels=[0, 1]
        ).ravel()

        results.append({
            "model": experiment,
            "threshold_name": threshold_name,
            "threshold": float(threshold),
            "average_precision": average_precision_score(
                y, probabilities
            ),
            "precision": precision_score(
                y, predictions, zero_division=0
            ),
            "recall": recall_score(
                y, predictions, zero_division=0
            ),
            "f1": f1_score(
                y, predictions, zero_division=0
            ),
            "f2": fbeta_score(
                y, predictions, beta=2,
                zero_division=0
            ),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_negatives": int(tn),
        })


# 6. Export the experiment report
report = pd.DataFrame(results)

print("\nFINAL CALIBRATION COMPARISON")
print(report.to_string(index=False))

output = REPORT_DIR / "hpo_calibration_comparison.csv"
report.to_csv(output, index=False)

print("\nReport saved:", output)
