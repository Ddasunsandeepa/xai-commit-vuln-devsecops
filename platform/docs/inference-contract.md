# Inference and asynchronous worker contracts, version 1

## Inputs

`app/intelligence/contracts.py` defines frozen, extra-field-rejecting Pydantic objects. They are future internal provider boundaries; no public inference route exists.

| Contract | Meaning |
|---|---|
| `CommitInput` | Full 40/64-character commit identifier, message, unified diff, changed file metadata, detected languages and analysis configuration |
| `FunctionInput` | Function source text, optional language/function name/repository-relative file/commit, explicit before/after/unknown source state and analysis configuration |
| `AnalysisConfiguration` | Exact model identifier/version, optional preferred language and bounded input limits |
| `ChangedFile` | Normalized repository-relative path, change type, optional detected language and binary marker; never a filesystem read instruction |

Transport safety ceilings: message 65,536 UTF-8 bytes; diff 2,097,152 bytes; function source 1,048,576 bytes; 1,024 changed files; analyzed content plus file metadata 4,194,304 bytes. Callers may tighten limits but cannot increase ceilings. Fields also have bounded character/list sizes. Limits reject oversized inputs, including multi-byte content; they do not silently truncate or change research preprocessing. Metadata/count conventions are defined by the validator. Future HTTP ingestion needs pre-parse body-size/rate limits as a separate control.

Model preprocessing limits are different from transport limits. CodeJIT research records declare 32,768 raw patch bytes, 256 model tokens and a nominal 64-token message allocation with the original code's dynamic reallocation. Phase 4A does not implement or alter this transformation. Source-state compatibility for Big-Vul is not inferred: its training script uses `func_before`; post-change function analysis needs explicit validation.

## Providers and outputs

`CommitProvider` and `FunctionProvider` are separate Protocol interfaces. The only concrete production class is `UnavailableProvider`, which validates the requested model pin and rejects commit/function contract substitution. It performs no loading or execution and returns `execution_status=unavailable`, `reason_code=inference_disabled`.

`InferenceOutput` contains:

- Model identifier/version, distinct evidence type and prediction target.
- Optional score, threshold and positive/negative dataset-label decision (not a confirmed security verdict).
- Calibration status, measured coverage, raw patch/token truncation flags, visible evidence counts/source, explanation scope and limitations.
- Execution status, sanitized reason code and optional duration.

Unavailable/unsupported/insufficient-evidence/failed outputs cannot contain a score, threshold, decision, measured duration/coverage, visible evidence or an explanation claim. Unknown coverage stays null; it is never reported as 0% or 100%. Completed model outputs require a score, threshold, consistent decision label and duration. Coverage fractions require counts, a named method and arithmetic consistency. Visible metadata contains scope/counts only, not raw code or arbitrary secrets.

Evidence/target pairs are enforced:

| Evidence | Target |
|---|---|
| commit_model | historically_inferred_vulnerability_contributing_commit |
| function_model | function_vulnerability_label |
| static_analysis | static_analysis_observation |
| manual | manual_review_observation |

No provider emits real predictions in this phase. Tests use synthetic values only for schema checks. A future `calibrated` output requires a separately reviewed calibration artifact/protocol; current registry calibration states are unknown or uncalibrated.

## Future worker boundary

`app/workers/contracts.py` defines `ModelPin`, `JobClaim` and a `ScanExecutor` Protocol only. No queue consumer, Celery app, dispatcher implementation, worker credentials or database grants are added. Claim fields include organization/job/worker identity, lease identifier/expiry, attempt, idempotency key, immutable model/registry pins and resource ceilings.

The future execution design must implement:

1. **Authorization:** a dedicated restricted non-owner worker login without migration or BYPASSRLS privileges. Authenticate the worker and authorize a specific organization/job lease server-side. An organization UUID in a queue message is not proof of authorization. Do not reuse user-controlled transaction context as a worker credential.
2. **Claiming:** short transaction, tenant context, eligible pending job lock (`FOR UPDATE SKIP LOCKED` or equivalent), version/lease checks and atomic pending-to-running transition. No claim SQL is enabled yet; any new RLS policy/migration requires security review.
3. **Idempotency:** unique execution identity over organization, job, pinned model version and input digest. Reject conflicting duplicate claims. Queue delivery is at-least-once; never assume exactly-once execution.
4. **Transaction boundaries:** commit the lease/claim before expensive inference. Run bounded local inference outside the database transaction. Open a fresh tenant-authorized transaction to validate lease/status and persist findings plus final state atomically. Queue publication requires an outbox or equivalent commit-safe mechanism.
5. **Retries:** only transient infrastructure failures, bounded to three attempts with backoff and lease expiry handling. Invalid/unsupported inputs and missing models are not retried indefinitely. Resource exhaustion should terminate the attempt safely.
6. **Cancellation:** pending cancellation remains available now. Future workers recheck cancellation before loading inputs, between chunks and before persistence. A stale/completed/cancelled lease must never write findings or mark a job completed.
7. **Evidence persistence:** composite organization/job constraints, one record per model evidence type/version and idempotency key, sanitized structured explanation/coverage and calibrated-score semantics. Function and commit evidence remain separate. No fabricated finding on failure or unavailable models.
8. **Model pins:** resolve exact immutable registry/model versions at claim time, verify allowlisted local artifact hashes, and record preprocessing/threshold/input digests. Do not resolve a moving latest alias midway through a job.
9. **Resource controls:** contract ceilings of 300 seconds, 8,192 MiB and eight pinned models; defaults 120 seconds/2,048 MiB. Enforce CPU/GPU/concurrency/file/byte limits in the execution runtime, not merely in schema metadata. No enforcement runtime exists yet.
10. **Failures and audit:** fixed allowlisted reason codes and request/job identifiers, never raw exception strings, access tokens, credentials, private diffs or source text. Keep sensitive diagnostics in access-controlled systems with explicit redaction. Operators must distinguish missing artifacts, failed integrity, unsupported input and model execution errors.

Worker role/policy/lease/idempotency schema and proof of tenant isolation are Phase 4B prerequisites. Existing `ScanJob` lifecycle vocabulary and pending/cancel API are unchanged; this document does not enable running/completed transitions.
