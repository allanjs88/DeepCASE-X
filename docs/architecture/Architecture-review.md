# DeepCASE AWS architecture review

Reviewed 10 December 2026 against the DeepCASE-X deployment documentation, infrastructure and application code. This is a review of the documented implementation, not a fresh AWS resource inventory.

## Files and scope

- `Architecture-reviewed.drawio`: editable copy of the complete original document. Only the **Architecture** tab is replaced.
- `Architecture-reviewed.svg` and `Architecture-reviewed.png`: previews of the revised Architecture tab.
- The source `/home/allanmurillo/Downloads/Architecture.drawio` is unchanged. The other six tabs are preserved byte-for-byte.

## Main corrections

| Original representation | Revised representation and reason |
| --- | --- |
| Generic AWS API/UI with Kubernetes imagery | One EC2 review service hosting React/Vite and FastAPI in a container. Kubernetes is not part of this deployment. |
| SageMaker preprocessing shown as implemented | Current preprocessing runs locally and uploads the prepared graph cache to S3. Managed batch preprocessing is proposed separately. |
| Model connected directly to API | SageMaker writes model and evaluation artifacts to S3; the current API reads saved review results. Live model inference is future work. |
| Missing image distribution | Local Podman builds training and review images; ECR stores them for SageMaker and EC2 to pull. |
| Storage unclear; Neptune imagery | S3 stores datasets, training artifacts and derived analysis. Graphs are prepared data structures; no Neptune database was provisioned. |
| Cluster and analyst severity meanings mixed | Current exploratory DBSCAN clusters are separated from future human SOC tags and severity. |
| Enterprise SIEM screenshot mixed with DeepCASE deployment | Enterprise SIEM/OpenSearch is an explicitly proposed upstream integration. LANL remains the current experimental data source. |

## Current flow

1. Prepare causal context and graphs locally and upload `graphs.pt` to a versioned S3 dataset prefix.
2. Build and publish container images to ECR. SageMaker AI runs the training image on `ml.g5.xlarge`, saves artifacts to S3 and emits logs to CloudWatch. Training compute ends with the job.
3. Analyze the frozen model locally using its original graph cache. Export event review and exploratory embedding clusters, then upload derived JSON to a separate versioned S3 analysis location. The depicted 10 clusters and 157 unclustered events belong to the reviewed run, not every future run.
4. The EC2 host retrieves selected artifacts and mounts them read-only into the review container. React/Vite displays results through FastAPI. This API does not load model weights or predict new events.
5. Operators access the review service through an IAM-authorized Systems Manager port-forwarding session. The temporary Cloudflare demo is an external, outbound tunnel with password protection; it is not Route 53 configuration and is blocked by the reported corporate filter.

The separate SageMaker notebook is an on-demand analysis workspace, not the training job or API host. Compute can be stopped between sessions; retained S3, EBS, ECR and log storage can still incur charges.

## Proposed next phase

The dashed section is a logical proposal, not infrastructure already deployed:

- Export approved SIEM event batches; validate their schema and preserve the causal context required to construct graphs.
- Apply the versioned preprocessing vocabulary and frozen model/interpreter consistently. Define handling for previously unseen events.
- Save predictions and cluster membership with model, dataset and preprocessing versions. Select batch inference or an online service based on latency and workload requirements.
- Store SOC tags separately from model predictions, recording the analyst, time and revision history. Define how cluster identity is scoped to a run so tags are not silently transferred between unrelated clusters.
- Curate and evaluate analyst feedback before retraining; no automatic feedback-to-training loop is implied.
- Agree on authenticated, company-approved presentation and application access. A different hostname alone does not establish approval or resolve corporate access policy.

## Diagram validation

The generated draw.io XML parses successfully, all cell IDs are unique, and all 20 connectors reference existing cells. The revised tab contains 97 native editable vertices. PNG/SVG previews were inspected for legibility and connector/label overlap. The previews are rendered from the same layout specification; the file has not been interactively tested in the draw.io editor.
