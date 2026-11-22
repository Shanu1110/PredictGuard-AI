# PredictGuard AI — Deployment Runbook

## Purpose

Deploy a verified PredictGuard AI model and application release with rollback capability.

## Pre-deployment Checks

- Confirm the intended application version and Git commit.
- Verify the model artifact inventory against a trusted registry record.
- Confirm the expected feature schema and decision threshold.
- Verify compatible AutoGluon and LightGBM dependencies.
- Run unit tests and real-model inference regression tests.
- Build and start the release container.
- Verify API readiness and sample predictions.
- Review container memory requirements and image security findings.

## Deployment

1. Identify the approved immutable release image.
2. Deploy to staging with restricted access.
3. Validate model loading and inference output.
4. Review startup logs, error rate and latency.
5. Obtain release approval.
6. Promote the verified release to the target environment.
7. Monitor availability and prediction behavior after deployment.

## Rollback Conditions

Consider rollback if:

- Readiness checks fail.
- The model cannot load.
- Input schema validation produces widespread errors.
- Error rate rises materially above the agreed service objective.
- Inference results unexpectedly differ from the approved regression baseline.
- A release contains an identified security or artifact-integrity issue.

## Rollback Procedure

1. Pause release promotion.
2. Identify the last known-good application and model combination.
3. Restore the approved immutable release or prior cloud revision.
4. Verify API readiness.
5. Run inference smoke tests.
6. Confirm error rates and latency recover.
7. Record the incident and corrective actions.

## Post-deployment Review

Document the deployed version, release approver, test evidence, observed metrics, incidents and follow-up actions.