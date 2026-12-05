# Local migration validation — 2026-12-05

## Completed checks

- Installed `deepcase-x` and the independent API into a new Python 3.12 virtual
  environment using the declared dependencies. `pip check` found no conflicts.
  Validated versions are recorded in `requirements/constraints-python312-cpu.txt`.
- Nine model/data/pipeline/deployment tests passed: causal windows, same-timestamp
  exclusion, splits, graph influence, original DBSCAN reuse, frozen model weights,
  separate training/review, label isolation, checkpoint/cache compatibility,
  no-overwrite behavior, SageMaker artifact wiring, and safe archive reading.
- Six API tests passed: filtering, pagination, metrics, clusters, graphs, missing
  data, liveness independent of baseline artifacts, and hybrid readiness.
- TypeScript checking and the production Vite build passed after an offline
  frozen-lockfile install from the existing package cache.
- Built independent Python wheels for the model and API. Verified the model wheel
  contains the native C filter source, original MIT license, and provenance file.
- Verified all 23 copied artifact SHA-256 hashes and all vendored original-source
  hashes. No raw LANL scan or full retraining was needed for the migration.
- Completed a real-cache smoke run: one epoch with 32 fit/calibration samples;
  exported a separate review of 16 events with two attention iterations. These
  ignored local outputs are explicitly marked as smoke runs.
- Queried migrated historical artifacts through the API: hybrid summary returned
  2,163 events and 5 clusters; baseline summary returned 8,539 events and F1
  0.7111111111111111. A historical event graph lookup succeeded. These are existing
  results, not newly established hybrid detection performance.
- Generated the three SageMaker request documents locally with placeholder
  account resources. No AWS calls were made by the generator.

## Environment notes and limits

Network downloads and the API TestClient's event loop required execution outside
the restricted sandbox; both succeeded through the approved tool path. Normal
sandboxed API tests stalled in the event loop, rather than failing an API assertion.
PyTorch and Starlette emitted upstream deprecation warnings; tests completed.

Docker is not installed here, so container builds and SageMaker execution remain
unverified. No ECR upload, S3 upload, billable AWS job, or hosted service was
created. Authentication, direct S3 result access, deployment infrastructure, and
online event scoring remain separate deployment work. The initial runtime is CPU.
