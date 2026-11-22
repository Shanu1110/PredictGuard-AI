I built PredictGuard AI, an end-to-end predictive-maintenance prototype using AutoGluon, LightGBM, FastAPI and Python.

The objective was to classify machine-failure conditions from industrial sensor measurements such as temperature, rotational speed, torque and tool wear.

I began with AutoGluon model comparison, then investigated class imbalance and feature importance. I engineered physics-based features including mechanical power, temperature difference and a wear–torque interaction, and compared them using repeated development splits.

I also performed LightGBM hyperparameter optimization and threshold calibration. My selected model achieved approximately 90.3% average precision, 98.3% precision and 83.8% recall on a synthetic-data benchmark.

For inference, I implemented a FastAPI backend with Pydantic input validation, reusable feature engineering, model loading, batch prediction and integration tests. I also developed Docker configurations, CI/CD workflows and monitoring components as part of the application's MLOps architecture.

One important limitation is that the dataset is synthetic, so the benchmark doesn't establish real industrial reliability. For a production deployment, I would prioritize external validation, probability calibration, model monitoring, authentication and controlled releases.