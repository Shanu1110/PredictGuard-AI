
from pathlib import Path

import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data" / "machine_data.csv")

_, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["Machine failure"],
)

X_test = test_df.drop(columns=["Machine failure"])
y_test = test_df["Machine failure"]

predictor = TabularPredictor.load(
    str(ROOT / "models" / "baseline_v1")
)

models = ["LightGBM", "WeightedEnsemble_L2"]
results = []

for model_name in models:
    print(f"\n{'=' * 50}")
    print(f"Evaluating: {model_name}")

    predictions = predictor.predict(
        X_test, model=model_name
    )

    probabilities = predictor.predict_proba(
        X_test, model=model_name
    )[1]

    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    results.append({
        "model": model_name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "average_precision": average_precision_score(
            y_test, probabilities
        ),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    })

    print("Confusion matrix:")
    print(cm)

comparison = pd.DataFrame(results)

print("\nFINAL MODEL COMPARISON")
print(comparison.to_string(index=False))

output = ROOT / "reports" / "model_comparison.csv"
output.parent.mkdir(parents=True, exist_ok=True)

comparison.to_csv(output, index=False)
print("\nSaved comparison to:", output)
