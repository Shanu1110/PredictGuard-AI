
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from autogluon.tabular import TabularPredictor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
    brier_score_loss,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import prepare_features

LABEL = "Machine failure"
MODEL = "LightGBM\\T1"
THRESHOLD = 0.50

MODEL_PATH = ROOT / "models" / "hpo_experiments" / "tuned"
REPORT_PATH = ROOT / "reports"

REPORT_PATH.mkdir(exist_ok=True)

# Load source data.
df = pd.read_csv(ROOT / "data" / "machine_data.csv")

# Recreate the previous outer test partition.
_, test_df = train_test_split(
    df,
    test_size=0.20,
    stratify=df[LABEL],
    random_state=42,
)

X_test = prepare_features(
    test_df.drop(columns=[LABEL])
)
y_test = test_df[LABEL]

# Load frozen model; do not retrain.
predictor = TabularPredictor.load(str(MODEL_PATH))

assert predictor.positive_class == 1

available_models = predictor.model_names()
if MODEL not in available_models:
    raise ValueError(
        f"Model {MODEL!r} not found: {available_models}"
    )

# Validate the model input schema.
expected = list(predictor.original_features)

if set(expected) != set(X_test.columns):
    raise ValueError(
        f"Schema mismatch. Expected: {expected}, "
        f"received: {list(X_test.columns)}"
    )

X_test = X_test[expected]

# Predict probabilities and classes.
probs = predictor.predict_proba(
    X_test,
    model=MODEL,
)[1]

preds = (probs > THRESHOLD).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, preds, labels=[0, 1]
).ravel()

metrics = {
    "average_precision": float(
        average_precision_score(y_test, probs)
    ),
    "precision": float(
        precision_score(y_test, preds, zero_division=0)
    ),
    "recall": float(
        recall_score(y_test, preds, zero_division=0)
    ),
    "f1": float(
        f1_score(y_test, preds, zero_division=0)
    ),
    "f2": float(
        fbeta_score(
            y_test, preds, beta=2, zero_division=0
        )
    ),
    "brier_score": float(
        brier_score_loss(y_test, probs)
    ),
    "true_positives": int(tp),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_negatives": int(tn),
}

metadata = {
    "project": "PredictGuard AI",
    "version": "1.0.0-candidate",
    "model": MODEL,
    "model_path": str(MODEL_PATH),
    "threshold": THRESHOLD,
    "positive_class": 1,
    "features": expected,
    "metrics": metrics,
    "evaluation_note": (
        "Previously inspected held-out benchmark; "
        "not an independent external validation."
    ),
}

output = REPORT_PATH / "model_manifest.json"

with open(output, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("\nFINAL MODEL BENCHMARK")
print(json.dumps(metrics, indent=2))

print("\nModel manifest saved:", output)
