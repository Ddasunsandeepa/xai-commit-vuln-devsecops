# Phase 4B.3.4 runtime readiness — 27 December 2026

**Recommendation.** Build one tenant-scoped scan from submission to result using an explicitly simulated executor in Phase 4C. In parallel, identify an available dedicated T4-class worker for Phase 4D. Qualify one CodeJIT candidate on that exact worker before allowing research scoring. Keep production disabled. This assessment uses repository sources, tests and recorded evidence. No inference or test suite was run.

## Evidence and readiness gates

| Gate | Assessment |
|---|---|
| Artifact integrity | [Staging](phase-4b3-2-scientific-staging.md) records ten verified publications and repeat checks. Six transformers, three fitted TF-IDF LR pipelines recovered from R75 and one frozen calibrator. Recheck bytes on the target host. |
| Development compatibility | [Completion](phase-4b3-3-completion.md) and [candidate matrix](phase-4b3-3-authoritative-transformer-runtime.md) record all six e12-original-v1 GraphCodeBERT and CodeBERT code, combined and message candidates. All 1,938 scores matched exactly across the same 323 commits in 63 repositories. Maximum error and disagreements were zero. Summary SHA-256 `fe63cf7e477010e1ed90e30ba0ee44131bcbdd83d2252c50dd2fd622097614f9`. |
| Local compatibility | Preserve the GTX 1650 Max-Q graphcodebert_code failure. 117 of 323 differences exceeded 0.0001, maximum 0.000651896, zero class disagreements. Receipt SHA-256 `83971c2a2e1b60b870342f8bcf7bd42eebfbe97bd0f2e694ee052114f7f314f9`. Cross-device equivalence remains unverified. |
| Deployment and activation | Pending target runtime evidence, worker integration, tenant isolation tests and explicit activation. The Kaggle profiles establish development compatibility within their reviewed sessions. No persistent service or production authority follows. |

## Existing implementation

Paths below are relative to `platform/`.

| Area | Reuse and remaining work |
|---|---|
| Identity and storage | `backend/app/core/auth.py`, `core/database.py`, `services/tenants.py` and the foundation migration provide identity, tenant context, scoped lookups, audit and PostgreSQL isolation. `models/domain.py` has organization-bound repositories, jobs, findings and audit events. Extend persistence for immutable inputs, claims and per-candidate results with provenance. |
| Scan lifecycle | `api/tenants.py` and `schemas/api.py` support create, list, detail and pending cancellation. Repository ID and 40/64-character hexadecimal SHA validate request shape. Commit ownership, input extraction and model selection remain open. Running cancellation currently returns 409. |
| Routing | `intelligence/registry.py` and `api/model_registry.py` expose catalog metadata with disabled readiness. `scientific_registry.py` pins authoritative artifacts separately. Require an explicit versioned mapping. `routing/compatibility.py` checks all detected languages and validation evidence. `providers/base.py` separates commit and function contracts and returns unavailable when disabled. |
| Execution | `workers/contracts.py` defines ModelPin, JobClaim and ScanExecutor. No dispatch or claim loop. The 120-second default, 300-second maximum and 2,048 MiB default need explicit reconciliation with scientific stage limits. Keep verification and online job budgets separate. |
| Runtime | `inference-runtime/offline.py` is a narrow FP32 batch-one diagnostic. Reuse `authoritative_prefix.py`, `kaggle_candidate_replay_v2.py`, `backend/scripts/prepare_candidate_replay_v2.py`, `stage_scientific_artifacts.py` and `intelligence/recovery/` for pinned inputs, environment checks and comparison. Keep notebook transport outside the service. |
| UI and infrastructure | `frontend/src/components/workspace-pages.tsx`, `src/lib/api-types.ts` and `src/lib/server/proxy-policy.ts` already support tenant requests and model metadata. Add result retrieval and truthful availability states. `infrastructure/docker/compose.yaml` provides PostgreSQL 16, Redis 7 and Keycloak 26.8.2. The root devcontainer uses Python 3.10. Neither supplies the reviewed GPU worker. |

## Deployment choices

| Option | Practical minimum and decision |
|---|---|
| A. Local integration | Existing services, API, frontend and one CPU fixture executor. No GPU or weights. Disabled by default. Explicit simulation uses separate fixtures and stores no scientific score or finding. Start here. |
| B. Controlled local worker | One isolated process, one candidate resident, concurrency one, read-only verified artifacts and a separately qualified device and dependency lock. The 4 GiB GTX has a recorded failure. Keep it disabled unless a distinct profile passes every gate. CPU would also need separate qualification. |
| C. Dedicated remote GPU | Preferred research target if available. Start with one T4-class GPU, two CPU cores, 8 GiB host RAM, roughly 503 MB per bundle plus bounded scratch and image storage. These are planning estimates. Measure actual capacity. Use a private authenticated outbound worker connection, short-lived job authorization and no public model endpoint or direct database credentials. |
| D. Containers and Kubernetes | First qualify one digest-pinned container on a single host with offline dependencies, read-only mounts, restricted egress and explicit GPU assignment. Defer orchestration until demand warrants GPU scheduling, tenant quotas, secret isolation, health checks and rollout verification per image and device profile. |

Use the [reviewed H.2 environment](phase-4b3-3-kaggle-h2-environment.md) as a comparison point. Its T4 SM 7.5, driver 580.178.04, Python 3.13.16, Torch 2.11.0+cu130, CUDA 13.0, cuDNN 92700, Transformers 5.20.2, Tokenizers 0.23.3, Safetensors 0.8.0, Hub 1.33.0, pandas 2.3.3 and imported NumPy 2.1.3 are evidence, not an installation plan. Pin native libraries, distribution identities, import paths and backend settings. A matching GPU name alone is insufficient.

## Proposed readiness and execution contract

1. **Resolve** the authenticated organization, active repository and immutable commit through an authorized source. Verify membership of the commit in that repository. Bind parent choice, input digest, detected languages and mode. Reject ambiguous merges, missing inputs and oversized payloads explicitly. Never execute repository code or accept arbitrary fetch targets.
2. **Pin** candidate ID, version, registry revision, scope, target, input mode, checkpoint, configuration, tokenizer, preprocessing and semantic digests. Record development status and evidence independently of deployment status, target image and device identity, runtime lock, resource limits and numerical receipt.
3. **Gate** dispatch on compatible language evidence, supported mode, verified deployment, healthy provider and a separate current research approval for the exact tuple. Recheck at claim time. Default to disabled on drift or revocation. Return unsupported, insufficient evidence, unavailable or failed with reason codes and null scores. No fallback.
4. **Execute** through the existing scan API and an atomic database claim with expiring lease, organization-bound idempotency and bounded attempts. Use the database as the job authority. Enforce deadlines and memory limits, cancel cooperatively then terminate overdue execution. Reject stale or cancelled writes. Persist terminal status, result and audit atomically. Keep raw source and credentials out of logs.
5. **Return** tenant-scoped results with input and model pins, runtime and approval references, score kind, threshold, decision, calibration state, visibility, explanation method and limitations. Keep simulation visibly separate. Future comparisons use independent results on the same input digest. No averaging, ensemble or automatic substitution.

## Minimal target qualification

Choose graphcodebert_code first to test the simplest patch path against the known local failure. Reuse its original reference, semantics and frozen development fixtures. Verify artifacts, sources and environment on the actual worker, then run synthetic CUDA capability, exact tokenizer parity, strict checkpoint loading and bounded batch-four execution. Preserve all receipts and stop on any failed gate.

Use 323 canonical commits across 63 repositories, 81 batches with three rows last, maximum length 256 and exact pre-padding IDs, padded IDs and masks. Preserve the first 32,768 raw patch bytes with UTF-8 replacement, native special tokens and mode-specific allocation. Message-only permits 254 content tokens. Combined starts with 64 message tokens and redistributes unused patch capacity within 252 content tokens.

Require evaluation mode, gradients disabled, CUDA FP16 autocast and FP32 softmax column 1. Compare historical versus platform and each against frozen development scores. Require maximum absolute error ≤ 0.0001 and zero disagreements at score ≥ 0.5. Record mean error, exact matches, exceedances, timings and memory. Enforce 3,000 MiB peak reserved, 500 MiB minimum sampled free and 600 seconds per verification stage. Sampling cannot establish continuous headroom. Measure service latency separately and verify the actual single-request batching path before activation. Never silently change precision or padding.

## Scientific integration after the first vertical slice

The [reconciliation](phase-4b3-1-scientific-reconciliation.md) documents prior research and adapter gaps. Keep independent evaluation outside this work.

| Component | Remaining platform gate |
|---|---|
| TF-IDF LR | Existing fitted pipelines have research reload parity. Verify trusted bytes and isolated scikit-learn 1.6.1 loading before any deserialization. Match mode-specific features, class order and development outputs under a predeclared criterion. |
| Structural windows | Reuse historical candidate generation, contiguous, uniform, anchored greedy and seeded random selection. Verify ordered indices, ties, exhaustion and actual counts. Bound full tokenization separately from the eight-window budget. Verify FP32 batch-four window scores and max aggregation independently of prefix FP16. |
| Calibration | Apply only to the validated greedy route. Preserve clipped-score logit and log1p(actual windows), saved standardization, coefficients and sigmoid. Verify intermediate features and output against frozen fixtures. In-sample parity cannot demonstrate calibration benefit. |
| Visibility and XAI | Verify token offsets and changed-line, hunk and file unions, distinguishing partial from complete coverage. Unknown visibility stays null. Exposure is distinct from attribution. Require method-specific explanation checks and evidence links before displaying any attribution. |
| Assistance and Big-Vul | Defer agentic assistance until tenant-scoped evidence citations, abstention and untrusted-input tests pass. Keep CodeJIT research commit labels separate from Big-Vul function labels. Function extraction, artifact verification and provider qualification require their own gates. Neither score establishes an actual vulnerability. |

## RJ4 implementation order

Relative estimates assume one developer and existing services. GPU access and review lead time are separate dependencies.

| Milestone | Complexity and dependencies | Acceptance |
|---|---|---|
| 4C.1 Selection and input | Medium. Existing API, registry and authorized fixture source. | One explicit pinned candidate and immutable input. Cross-tenant, archived, incompatible, missing and disabled cases cannot score. |
| 4C.2 Async workflow | High. 4C.1 and reviewed persistence migration. | Submit, poll, cancel and retrieve a simulated result in the UI. Duplicate delivery, lease expiry, timeout, worker crash and cancellation races yield at most one terminal result. Tenant isolation and audit verified. |
| 4D.1 Target qualification | High. Available GPU and approved runtime lock. Can run alongside 4C using existing offline tools. | One candidate passes the target gates above with preserved receipts and a reviewed serving budget. Failure leaves it disabled. |
| 4D.2 Research worker | High. 4C.2, 4D.1 and separate activation decision. | One authorized commit completes through the real provider with traceable provenance. Drift, revocation, failure and cancellation prevent score publication. Production remains disabled. |
| 4D.3 Extensions | High per scientific route. Depends on 4D.2 and component-specific checks. | Add candidates individually after qualification. Show separate comparable results and verified evidence only. Defer structural, calibration and agentic features if they threaten the core demonstration. |

Parallel work can cover UI fixtures, tenant failure cases, artifact mapping and a hardware availability check. Reuse `backend/tests/test_{identity,foundation,model_registry,scientific_staging,scientific_reconciliation,offline_inference,authoritative_prefix,native_prefix_verification,candidate_replay_v2}.py` and `frontend/tests/foundation.test.tsx`. Add service-backed lease, RLS and browser tests during implementation.

**Next review decision.** Approve 4C.1 with a controlled fixture repository and explicit model mapping. Confirm access to a suitable isolated GPU before scheduling 4D.1. If unavailable, demonstrate the simulated workflow alongside the preserved offline evidence.
