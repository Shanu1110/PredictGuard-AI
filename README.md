# PredictGuard AI

Explore how changing an alert threshold trades missed machine failures for false alarms. The walkthrough uses recorded scores from a synthetic maintenance dataset.

**[Interactive walkthrough](https://shanu1110.github.io/Portfolio-Shanu/demos/#predictguard)** · [Engineering decisions](#engineering-decisions) · [Test evidence](#test-evidence) · [![CI](https://github.com/Shanu1110/PredictGuard-AI/actions/workflows/contracts.yml/badge.svg)](https://github.com/Shanu1110/PredictGuard-AI/actions/workflows/contracts.yml)

[![PredictGuard AI portfolio walkthrough](https://raw.githubusercontent.com/Shanu1110/Shanu1110/565ebdc1edb3c3e1246a00e0241858684d1cdcb6/previews/predictguard.png)](https://shanu1110.github.io/Portfolio-Shanu/demos/#predictguard)

## Architecture

```mermaid
flowchart TD
    A[Machine readings] --> B[FastAPI input validation]
    B --> C[Model inference]
    C --> D[Failure probability]
    D --> E[Decision threshold]
    E --> F[Alert or normal result]
    B --> G[Request logs and timing]
```

## Engineering decisions

A decision threshold lets operators change the alert policy without retraining the model. Lowering it can catch more failures at the cost of additional inspections. The API [logs request IDs and duration](api/main.py) to help trace latency. A healthy process still needs a loaded model to serve predictions.


## Test evidence

[GitHub Actions run](https://github.com/Shanu1110/PredictGuard-AI/actions/runs/50651570868) · **9 tests passed** · 100% statement coverage of `api.schemas`. The run includes a downloadable JUnit report. Coverage applies only to the named code.

Run `python -m pip install "pydantic>=2,<3" pytest` and `python -m pytest -q test_prediction_contract.py`. [These tests](test_prediction_contract.py) exercise input ranges, batch limits and probability validation without loading a model. They do not measure prediction quality.

## Problem Statement

Industrial equipment produces sensor readings including temperature, torque, rotational speed and accumulated tool wear.

The objective is to classify whether a machine is in a failure state and help users prioritize potentially high-risk observations.

## Technology Stack

- **Machine Learning:** AutoGluon, LightGBM, scikit-learn
- **Data Processing:** Python, Pandas, NumPy
- **Backend:** FastAPI, Pydantic
- **Frontend:** Streamlit
- **Testing:** Pytest
- **Infrastructure:** Docker, Docker Compose
- **Automation:** GitHub Actions
- **Monitoring:** Data drift checks, structured logging, latency benchmarks

## Machine Learning Development

The project includes:

1. Exploratory data analysis and class-imbalance investigation
2. Baseline AutoML training and model comparison
3. Permutation feature importance
4. Physics-based feature engineering
5. Hyperparameter optimization
6. Decision-threshold calibration
7. Model serialization and inference
8. Evaluation and performance benchmarking

## Model Results

Selected candidate: **Tuned LightGBM**

| Metric | Previously inspected benchmark |
|---|---:|
| Average Precision | 0.9030 |
| Precision | 0.9828 |
| Recall | 0.8382 |
| F1 Score | 0.9048 |
| F2 Score | 0.8636 |
| Brier Score | 0.00691 |

Of 68 failure cases in 2,000 records, 57 were detected and 11 were missed. One of 1,932 non-failures triggered a false alarm.

These results are from a synthetic dataset and a holdout previously inspected during development. They do not represent independently verified production performance.

## API Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Application liveness |
| `GET /ready` | Model readiness |
| `POST /predict` | Single-machine prediction |
| `POST /predict/batch` | Batch prediction |

## Local Setup

For the model-backed path, use [Compose](compose.yaml) with the model in `models/hpo_experiments/tuned` and the corresponding manifest in `reports/model_manifest.json`. Check `http://localhost:8000/ready` before sending predictions. The hosted walkthrough needs neither file.

1. Install Python 3.11 and create a virtual environment.
2. Install compatible application dependencies.
3. Provide the approved model artifacts and model manifest.
4. Configure environment variables from `.env.example`.
5. Start FastAPI.
6. Start the Streamlit dashboard.
7. Run unit and integration tests.

## Docker

The repository contains separate Docker configurations for the inference API and Streamlit dashboard.

Build and start the local container stack with:

```bash
docker compose up --build -d
```

The Docker deployment requires compatible local model artifacts.

## Monitoring

Monitoring components are designed to support:

- Numerical feature drift using PSI
- Categorical distribution changes
- Model artifact integrity verification
- API request tracing and structured logs
- Inference latency and throughput benchmarking

## Limitations

- The AI4I dataset is synthetic.
- The model predicts failure classification, not remaining useful life.
- It has not been validated on real industrial equipment.
- Prediction probabilities are not guaranteed to be calibrated.
- The current benchmark is not a fully independent external evaluation.
- Operational security and cloud deployment require additional verification.
