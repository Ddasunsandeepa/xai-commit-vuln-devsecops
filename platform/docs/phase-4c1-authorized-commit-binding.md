# Phase 4C.1 — Authorized commit input and explicit model binding

27 December 2026. **Implemented and verified for the synthetic fixture, ready for operator review.** The existing API, registry, tenant controls and workspace handle a bound pending scan. Inference remains disabled. The [Phase 4B.3.3 evidence](phase-4b3-3-completion.md) remains intact. No model execution, scientific data access, external repository access or worker dispatch was needed.

## Request and authorization

Use the existing `POST /api/v1/organizations/{organization_id}/scan-jobs` with an authenticated owner, admin, analyst or developer. The existing identity and membership checks require an active organization. The API locks the tenant-scoped repository row during creation and rejects archived repositories. The optional `model` object opts into binding. Legacy requests retain their existing pending metadata behavior with `binding: null` and no verified commit membership. Only a bound request has a resolved input.

The sole authorized source is an embedded, immutable two-commit synthetic repository. The server matches provider `other`, external ID `vulnintel-fixture-v1`, URL `https://example.invalid/vulnintel-fixture-v1` and branch `main`. These are identifiers for a shared public fixture, never fetch targets. Each organization must register its own record. The resolver accepts a full SHA, normalizes case and looks it up in the fixed fixture. It supports exactly one known parent. Root, merge and missing-parent cases fail explicitly. The test reconstructs both Git commit object IDs from the synthetic trees, metadata and messages. No user-selected filesystem, Git command, hook or remote is involved.

Example for organization UUID ending in 2 and repository UUID ending in 1. Substitute the real IDs from registration.

```json
{
  "repository_id": "00000000-0000-0000-0000-000000000001",
  "commit_sha": "9c1f6c2190145637bfdbd59b631385b0923e545d",
  "trigger_type": "manual",
  "model": {"candidate": "graphcodebert_code", "version": "e12-original-v1", "mode": "code"}
}
```

The 201 response includes the existing job ID, tenant, repository, commit, trigger and timestamps plus these fields. List, detail and cancellation use the same response contract.

```json
{
  "status": "pending",
  "binding": {
    "candidate": "graphcodebert_code",
    "version": "e12-original-v1",
    "mode": "code",
    "input_sha256": "5267e3850e8f54a64460e3c70f5b418ce3823c999df9340f7a432359fa00fc38",
    "parent_sha": "0418c5306f18245d2bf0933eac74ae7e611607ca",
    "detected_languages": ["Python"],
    "compatibility": "insufficient_evidence",
    "reason": "compatibility_not_established",
    "development_profile": "H.2",
    "development_compatibility": "verified",
    "deployment": "unavailable",
    "inference_readiness": "disabled",
    "state": "awaiting_eligible_executor"
  }
}
```

The digest changes with tenant and repository IDs. Cancellation reports `cancelled` while retaining the original binding. A pending binding records intent only. The catalog has no validated CodeJIT language lists. The fixture's Python extension is detection evidence only. A known unsupported language is rejected. Missing language evidence is retained as insufficient. A future executor must recheck compatibility, deployment and explicit approval independently.

| Response | Condition |
|---|---|
| 401 / 403 | Missing identity, insufficient role or inactive organization |
| 404 | Repository outside the tenant, unauthorized fixture, missing commit or unknown candidate |
| 409 | Archived repository or version mismatch |
| 422 | Invalid SHA or request shape, root or ambiguous parent, unsupported mode or language, missing required content or excessive input |
| 503 | Catalog mapping unavailable or database failure |

## Canonical input and scientific identity

The frozen `fixture-commit-v1` contract contains organization and repository UUIDs, fixture ID, lowercase full commit and parent IDs, mode, complete message and unified patch, ordered changed-file metadata, detected languages, detector version and message/patch UTF-8 byte counts. The SHA-256 covers the UTF-8 encoding of the full JSON-mode model dump, including defaults and nulls, with recursively sorted object keys, array order preserved, separators comma and colon without spaces, unescaped Unicode, no BOM or added newline. Original embedded LF endings are retained. Actor, timestamps and model pins are outside the input digest. The complete message and patch are hashed for every mode. The existing CommitInput limits reject excessive input, including messages over 65,536 bytes and patches over 2,097,152 bytes. No historical prefix truncation or tokenization occurs here.

The versioned metadata snapshot maps public registry `research-inventory-1`, model version `research-v3-29d1307`, to `e12-original-v1` commit classifiers on the historical prefix route. The mapping is explicit. Catalog tuning thresholds and budgets remain catalog metadata. No fallback or ensemble applies.

| Public ID | Candidate | Mode | Reviewed profile |
|---|---|---|---|
| codejit-graphcodebert-code | graphcodebert_code | code | H.2 |
| codejit-graphcodebert-combined | graphcodebert_combined | combined | session2 |
| codejit-graphcodebert-message | graphcodebert_message | message | session3 |
| codejit-codebert-code | codebert_code | code | session4 |
| codejit-codebert-combined | codebert_combined | combined | session4 |
| codejit-codebert-message | codebert_message | message | session4 |

The server checks the canonical snapshot digest at import. The binding records the catalog and mapping versions, target, scope, route, checkpoint, configuration, tokenizer and tokenizer configuration SHA-256 values, historical family training source fingerprint, reviewed semantic payload fingerprint and development evidence reference. The six entries were checked against the pinned scientific registry, label attestation and accepted summary `fe63cf7e477010e1ed90e30ba0ee44131bcbdd83d2252c50dd2fd622097614f9`. Requests read only the local metadata snapshot. The public catalog exposes selection IDs and versions without private artifact paths or hashes.

## Persistence and migration

Revision `0002` adds one append-only `scan_bindings` row per tenant/job pair. The composite foreign key prevents cross-tenant references. RLS checks tenant context, membership, write role, requesting actor and matching pending job identity. Runtime grants permit only select and insert. The 16 KiB provenance limit covers metadata and digest. Raw messages and patches remain in the fixture. The job, binding and sanitized `scan.bound` audit event share a transaction. Legacy jobs retain `scan.created`. No findings are written. Existing job records and policies are preserved.

Use the separate migration owner URL from `platform/backend`. Obtain operator approval before applying to any shared or persistent database. Back up first and coordinate the API rollout because readiness now expects revision 0002.

```powershell
python -m alembic current
python -m alembic upgrade head
python -m alembic current
```

To roll back, stop new submissions, retain a backup of the binding rows, revert the API and run `python -m alembic downgrade 0001`. This drops binding provenance and retains scan jobs. Upgrade and downgrade were exercised only in disposable PostgreSQL 16 with Redis 7.2. No shared database was migrated.

## Manual UI verification

1. Sign in with repository management permission and register the fixture using the values above. Leave preferred language blank.
2. In Scan jobs choose Request scan, select the active fixture and enter the full example SHA. Choose Code only, then explicitly select graphcodebert_code. Changing modes clears the candidate.
3. Submit and open the resulting scan. Verify the identity, digest, detected language, insufficient evidence, unavailable deployment and disabled inference. Verify that no results appear. Cancel and confirm the state changes.
4. Repeat with the root SHA to verify rejection. Use Request only to exercise the legacy path. The models page displays the separate binding identity alongside the catalog record.

## Verification and scope

From `platform/backend`, using the existing locked API/test packages, disposable service URLs and restricted runtime role, the executed test command was

```powershell
python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_commit_binding.py tests/test_foundation.py tests/test_model_registry.py tests/test_identity.py tests/test_frontend_memberships.py -m "not identity"
```

**100 passed, zero failures or skips** in the selected suite. One existing Starlette TestClient deprecation warning for httpx. The database tests used synthetic authenticated principals with real PostgreSQL RLS, audit, readback, write rejection, isolation and rollback. Live Keycloak tests and browser automation were outside this run. Initial sandbox temporary-directory errors were resolved with approved test permissions. The initial invalid-request test used an unauthorized mock and was corrected to exercise validation after authorization.

From `platform/frontend`, `npm.cmd test -- --reporter=dot` passed 24 tests with zero failures or skips. `npm.cmd run typecheck -- --incremental false` and `npm.cmd run lint` passed. The locked packages were restored locally without manifest changes. `git diff --check` passed for changed tracked files.

**Changed files** relative to `platform/`

- New backend files under `backend/` include `app/intelligence/commit_binding.py`, `app/intelligence/commit-bindings.v1.json`, `alembic/versions/0002_scan_bindings.py` and `tests/test_commit_binding.py`.
- Extended backend files include `app/api/tenants.py`, `app/api/model_registry.py`, `app/api/system.py`, `app/services/tenants.py`, `app/models/domain.py`, `app/schemas/api.py` and `tests/test_foundation.py`.
- Extended frontend files include `src/components/action-form.tsx`, `src/components/workspace-pages.tsx` and `src/lib/api-types.ts`. Added `frontend/tests/commit-binding.test.tsx` and this document.

**Next review.** Phase 4C.2 should consume only explicitly bound jobs in a tenant-scoped simulated workflow with lease expiry, cancellation, idempotency and audit checks. Keep simulation distinct from scientific outputs. Preserve the [readiness plan](phase-4b3-4-runtime-readiness.md) for six transformer routes, TF-IDF baselines, structural selection and aggregation, validated calibration, token and changed-line visibility, XAI, evidence-grounded agentic assistance, GitHub CI/CD and final integrated evaluation. Big-Vul function analysis requires separate input and provider contracts. Production remains disabled.
