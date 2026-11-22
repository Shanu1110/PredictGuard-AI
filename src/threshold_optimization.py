
from pathlib import Path

import numpy as np
import pandas as pd

from autogluon.tabular import TabularPredictor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    fbeta_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "data" / "machine_data.csv")

LABEL = "Machine failure"

# 1. Separate an untouched 20% test set.
development, test = train_test_split(
    df,
    test_size=0.20,
    stratify=df[LABEL],
    random_state=42,
)

# 2. Split the remaining data into 60% training
# and 20% independent threshold calibration.
train, calibration = train_test_split(
    development,
    test_size=0.25,
    stratify=development[LABEL],
    random_state=42,
)

print("Training:", train.shape)
print("Calibration:", calibration.shape)
print("Test:", test.shape)

# 3. Train only LightGBM.
# AutoGluon will create an internal validation
# subset from the 6,000-row training portion.
predictor = TabularPredictor(
    label=LABEL,
    problem_type="binary",
    eval_metric="average_precision",
    path=str(ROOT / "models" / "lightgbm_threshold_v1"),
).fit(
    train_data=train,
    hyperparameters={"GBM": {}},
    time_limit=120,
    num_cpus=2,
    num_gpus=0,
)

# 4. Get probabilities on calibration data.
X_cal = calibration.drop(columns=[LABEL])
y_cal = calibration[LABEL]

p_cal = predictor.predict_proba(X_cal)[1]

# 5. Test candidate thresholds.
# F2 emphasizes recall more than precision.
thresholds = np.arange(0.05, 0.96, 0.05)
rows = []

for t in thresholds:
    pred = (p_cal > t).astype(int)

    rows.append({
        "threshold": round(float(t), 2),
        "precision": precision_score(
            y_cal, pred, zero_division=0
        ),
        "recall": recall_score(
            y_cal, pred, zero_division=0
        ),
        "f1": f1_score(
            y_cal, pred, zero_division=0
        ),
        "f2": fbeta_score(
            y_cal, pred, beta=2, zero_division=0
        ),
    })

table = pd.DataFrame(rows)

print("\nCALIBRATION THRESHOLD RESULTS")
print(table.to_string(index=False))

table.to_csv(
    REPORTS / "threshold_comparison.csv",
    index=False,
)

# 6. Choose the threshold with the highest F2
# on calibration data only.
best_row = table.loc[table["f2"].idxmax()]
best_t = float(best_row["threshold"])

print("\nSelected threshold:", best_t)
print("Calibration F2:", best_row["f2"])

# 7. Evaluate once on the untouched test set.
X_test = test.drop(columns=[LABEL])
y_test = test[LABEL]

p_test = predictor.predict_proba(X_test)[1]

for name, t in [
    ("Default", 0.50),
    ("Calibrated", best_t),
]:
    pred = (p_test > t).astype(int)
    cm = confusion_matrix(
        y_test, pred, labels=[0, 1]
    )

    print(f"\n{name} threshold = {t:.2f}")
    print("Precision:", precision_score(
        y_test, pred, zero_division=0
    ))
    print("Recall:", recall_score(
        y_test, pred, zero_division=0
    ))
    print("F1:", f1_score(
        y_test, pred, zero_division=0
    ))
    print("F2:", fbeta_score(
        y_test, pred, beta=2, zero_division=0
    ))
    print("Confusion matrix:\n", cm)

print("\nTest average precision:",
      average_precision_score(y_test, p_test))

# Save calibrated threshold for later API usage.
(REPORTS / "selected_threshold.txt").write_text(
    str(best_t)
)

print("\nExperiment completed.")
