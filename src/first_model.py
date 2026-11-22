
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from autogluon.tabular import TabularPredictor


# 1. Project paths
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "baseline_v1"
DATA_PATH = ROOT / "data" / "machine_data.csv"

DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


# 2. Download real-world-style industrial data
print("Downloading AI4I 2020 dataset...")
dataset = fetch_ucirepo(id=601)

X = dataset.data.features.copy()
y = dataset.data.targets["Machine failure"].copy()

# Select only sensor readings and known product type
features = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]

df = X[features].copy()
df["Machine failure"] = y.to_numpy()

df.to_csv(DATA_PATH, index=False)

print("\nDataset shape:", df.shape)
print("\nFirst five rows:")
print(df.head())
print("\nTarget class counts:")
print(df["Machine failure"].value_counts())


# 3. Train/test split
train_data, test_data = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["Machine failure"],
)

print("\nTraining rows:", len(train_data))
print("Testing rows:", len(test_data))


# 4. Train AutoGluon
predictor = TabularPredictor(
    label="Machine failure",
    problem_type="binary",
    eval_metric="average_precision",
    path=str(MODEL_PATH),
).fit(
    train_data=train_data,
    presets="medium_quality",
    time_limit=180,
    num_cpus=2,
    num_gpus=0,
)


# 5. Compare trained models
print("\nAUTOGLUON LEADERBOARD")
leaderboard = predictor.leaderboard(test_data)
print(leaderboard.to_string(index=False))


# 6. Predictions on unseen test data
X_test = test_data.drop(columns=["Machine failure"])
y_test = test_data["Machine failure"]

predictions = predictor.predict(X_test)

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0,
    )
)

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))


# 7. Calculate probability of machine failure
probabilities = predictor.predict_proba(X_test)[1]

results = X_test.copy()
results["actual_failure"] = y_test
results["predicted_failure"] = predictions
results["failure_probability"] = probabilities

print("\nSAMPLE PREDICTIONS")
print(
    results[
        [
            "actual_failure",
            "predicted_failure",
            "failure_probability",
        ]
    ].head(10)
)

print("\nSaved model to:", MODEL_PATH)
