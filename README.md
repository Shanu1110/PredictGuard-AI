# PredictGuard AI
### Predictive Maintenance with AutoGluon, FastAPI and MLOps

PredictGuard AI is an end-to-end machine-failure classification prototype that combines automated machine learning, feature engineering, model evaluation, REST APIs, interactive dashboards and MLOps practices.

The project demonstrates the development of a predictive maintenance application using the synthetic UCI AI4I 2020 dataset.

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

The benchmark contains 2,000 records, including 68 failure cases.

These results are from a synthetic dataset and a holdout previously inspected during development. They do not represent independently verified production performance.

## API Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Application liveness |
| `GET /ready` | Model readiness |
| `POST /predict` | Single-machine prediction |
| `POST /predict/batch` | Batch prediction |

## Local Setup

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

## Intended Use

An educational and portfolio demonstration of practical AutoML, predictive maintenance, ML serving and MLOps engineering.

Not intended for safety-critical or operational maintenance decisions without further validation.