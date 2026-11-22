
from pathlib import Path

import pandas as pd
import matplotlib

# Reports are saved to files, so no Tk GUI or Tcl installation is needed.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from autogluon.tabular import TabularPredictor

ROOT = Path(__file__).resolve().parents[1]
LABEL = "Machine failure"

MODEL_DIR = ROOT / "models" / "lightgbm_threshold_v1"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load the dataset
df = pd.read_csv(
    ROOT / "data" / "machine_data.csv"
)

# 2. Recreate the exact calibration split
development, _ = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df[LABEL],
)

_, calibration = train_test_split(
    development,
    test_size=0.25,
    random_state=42,
    stratify=development[LABEL],
)

# 3. Load the model trained in Lesson 3
predictor = TabularPredictor.load(str(MODEL_DIR))

print("\nBest model:", predictor.model_best)
print("\nAvailable models:")
print(predictor.model_names())

print("\nMODEL LEADERBOARD")
print(predictor.leaderboard().to_string(index=False))

# 4. Compute permutation feature importance
importance = predictor.feature_importance(
    data=calibration,
    model=predictor.model_best,
    feature_stage="original",
    subsample_size=2000,
    num_shuffle_sets=5,
    include_confidence_band=True,
)

print("\nFEATURE IMPORTANCE")
print(importance.to_string())

# 5. Save the results
importance.to_csv(
    REPORT_DIR / "feature_importance.csv"
)

# 6. Plot the rankings
plot_data = importance.sort_values("importance")

plt.figure(figsize=(10, 5))
plt.barh(
    plot_data.index,
    plot_data["importance"],
)
plt.xlabel("Decrease in Average Precision")
plt.ylabel("Feature")
plt.title("PredictGuard AI - Permutation Feature Importance")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "feature_importance.png",
    dpi=150,
)
plt.close()

print("\nFeature importance report saved.")
