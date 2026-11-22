
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from autogluon.tabular import TabularPredictor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
)


# STEP 1: Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "machine_data.csv"
MODEL_PATH = ROOT / "models" / "baseline_v1"
REPORT_PATH = ROOT / "reports"
REPORT_PATH.mkdir(parents=True, exist_ok=True)


# STEP 2: Load the dataset
df = pd.read_csv(DATA_PATH)

print("\n=== DATASET INFORMATION ===")
print("Shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nClass distribution:\n",
      df["Machine failure"].value_counts())


# STEP 3: Plot class distribution
plt.figure(figsize=(7, 4))
sns.countplot(data=df, x="Machine failure")
plt.title("Machine Failure Class Distribution")
plt.xlabel("Failure: 0 = No, 1 = Yes")
plt.tight_layout()
plt.savefig(REPORT_PATH / "class_distribution.png")
plt.close()


# STEP 4: Recreate original test split
_, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["Machine failure"],
)

X_test = test_df.drop(columns=["Machine failure"])
y_test = test_df["Machine failure"]


# STEP 5: Load trained AutoGluon model
predictor = TabularPredictor.load(str(MODEL_PATH))

print("\n=== SAVED MODEL ===")
print("Best model:", predictor.model_best)
print("Evaluation metric:", predictor.eval_metric)


# STEP 6: Make predictions
y_pred = predictor.predict(X_test)
y_prob = predictor.predict_proba(X_test)[1]


# STEP 7: Calculate evaluation metrics
metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "recall": recall_score(
        y_test, y_pred, zero_division=0
    ),
    "f1_score": f1_score(
        y_test, y_pred, zero_division=0
    ),
    "average_precision": average_precision_score(
        y_test, y_prob
    ),
}

print("\n=== EVALUATION METRICS ===")
for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")

pd.DataFrame([metrics]).to_csv(
    REPORT_PATH / "evaluation_metrics.csv",
    index=False,
)


# STEP 8: Plot confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Healthy", "Failure"],
).plot(cmap="Blues", values_format="d")

plt.title("PredictGuard Confusion Matrix")
plt.tight_layout()
plt.savefig(REPORT_PATH / "confusion_matrix.png")
plt.close()


# STEP 9: Plot precision-recall curve
precision, recall, thresholds = precision_recall_curve(
    y_test, y_prob
)

plt.figure(figsize=(7, 5))
plt.plot(recall, precision, label="AutoGluon")
plt.axhline(
    y=y_test.mean(),
    linestyle="--",
    label="Positive class prevalence",
)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.tight_layout()
plt.savefig(REPORT_PATH / "precision_recall.png")
plt.close()


# STEP 10: Save individual predictions
results = X_test.copy()
results["actual"] = y_test
results["predicted"] = y_pred
results["failure_probability"] = y_prob

results.to_csv(
    REPORT_PATH / "test_predictions.csv",
    index=False,
)

print("\nEvaluation completed.")
print("Reports saved in:", REPORT_PATH)
