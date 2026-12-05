# Infrastructure boundary

This first migration provides runnable CPU container definitions and offline
SageMaker API request generation. It does not provision accounts, IAM roles,
buckets, ECR repositories, networks, public endpoints, or frontend hosting.

Before submission, choose the AWS region, private S3 prefixes, ECR image URI,
SageMaker execution role, CPU instance/quota, and storage appropriate to the raw
LANL dataset. The role needs access to the selected S3 inputs/outputs, ECR image,
and CloudWatch logs; a submitter needs permission to pass that role. Scope these
to the actual account resources when adding infrastructure-as-code.

Application hosting is separate from SageMaker. The API container expects local
read-only artifacts. Production UI/API deployment still needs an authenticated
ingress and a mechanism to synchronize completed review artifacts from S3.
