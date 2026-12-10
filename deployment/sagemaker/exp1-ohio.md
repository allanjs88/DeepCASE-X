# Experiment 1 in Ohio

The full setup history, commands, verification evidence, and remaining steps are
maintained in [the SageMaker walkthrough](../../docs/sagemaker-setup-walkthrough.md).

Actual account and resource values are stored in the local Git-ignored `.env`.
See `.env.example` for the required variable names. AWS login credentials remain
managed by AWS CLI and are not stored in these files.

Build checks, ECR upload, and the GPU smoke job are confirmed. Downloaded logs
show NVIDIA A10G CUDA execution; SageMaker reports 119 billable seconds.
See walkthrough sections 16–17 for results download and the proposed full run.
The full training job also completed: 193 billable seconds and development F1
91.23%. See section 19 for the results and the API/UI artifact requirements.
