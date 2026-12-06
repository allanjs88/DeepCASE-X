# Experiment 1 in Ohio

The full setup history, commands, verification evidence, and remaining steps are
maintained in [the SageMaker walkthrough](../../docs/sagemaker-setup-walkthrough.md).

Actual account and resource values are stored in the local Git-ignored `.env`.
See `.env.example` for the required variable names. AWS login credentials remain
managed by AWS CLI and are not stored in these files.

Build checks and ECR upload are confirmed. Current step: verify execution-role
access and review the prepared smoke request at the Git-ignored
`experiments/runs/aws-smoke/request.json`. No training job has been submitted.
