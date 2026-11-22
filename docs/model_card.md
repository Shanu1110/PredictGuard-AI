# PredictGuard AI — Model Card

## Model Identity

- **Candidate version:** 1.0.0-candidate
- **Framework:** AutoGluon Tabular
- **Selected algorithm:** Tuned LightGBM
- **Model identifier:** LightGBM\T1
- **Decision threshold:** 0.50
- **Task:** Binary machine-failure classification

## Dataset

UCI AI4I 2020 Predictive Maintenance Dataset.

The dataset contains 10,000 synthetically generated observations of industrial machine operating conditions.

## Model Inputs

Six original features:

- Product type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

Three engineered features:

- Mechanical power
- Temperature difference
- Tool-wear and torque interaction

## Development Methodology

The model was developed using baseline comparisons, feature-engineering experiments, hyperparameter search and threshold-calibration experiments.

Selection was based on development-set comparisons.

## Recorded Benchmark

| Metric | Value |
|---|---:|
| Average precision | 0.9030 |
| Precision | 0.9828 |
| Recall | 0.8382 |
| F1 | 0.9048 |
| F2 | 0.8636 |
| Brier score | 0.00691 |
| True positives | 57 |
| False positives | 1 |
| False negatives | 11 |
| True negatives | 1931 |

## Known Limitations

The benchmark dataset was previously inspected during development and is not a fresh external evaluation.

The dataset is synthetic and incorporates generated failure mechanisms. Model performance cannot be assumed to transfer to real-world machines.

The model does not predict time to failure or remaining useful life.

The reported Brier score alone is insufficient to establish well-calibrated probabilities.

## Appropriate Use

Research, education, prototype demonstrations and controlled experiments.

## Inappropriate Use

Safety-critical maintenance decisions, autonomous industrial shutdown decisions or real production alerts without additional validation, monitoring and human oversight.

## Recommended Future Validation

- External real-equipment dataset
- Machine-level and time-based validation
- Probability calibration analysis
- Reliability and drift monitoring
- Cost-sensitive threshold assessment
- Independent operational acceptance testing