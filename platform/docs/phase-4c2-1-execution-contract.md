# Phase 4C.2.1 — Execution contract and durable job queue

PR #57 merged the accepted Phase 4C.1 correction. Local dev, origin/dev and origin/master were synchronized by fast-forward to `d1ed3fc611358abca51ba28f0f629e76ab55f549` before implementation. This phase is verified on disposable infrastructure. At checkpoint preflight the persistent stack was stopped. The last verified revision was 0003. Confirm the live revision after startup before rollout.

## Scope and authority

PostgreSQL owns job state. Redis remains a session and readiness dependency. No queue messages, scheduler, worker process, public worker route, model loading or result generator are introduced. The existing [scan API](../backend/app/api/tenants.py) uses the same authenticated tenant transaction, repository lock, fixture resolver, immutable binding and audit events. The [worker contract](../backend/app/workers/contracts.py) shares lease fields between the existing JobClaim and FixtureClaim. A fixture claim carries no model, input, score or idempotency key.

[Migration 0004](../backend/alembic/versions/0004_fixture_execution.py) adds three RLS-protected tables. The 31 December 2026 hardening review refined this unpublished revision.

- `scan_executions` contains one row for each explicitly requested fixture simulation. Composite foreign keys require both the tenant's scan job and its immutable binding. The row stores requester, execution kind, key and request digests, attempt count, maximum attempts, next availability, worker login, lease UUID, claim time, expiry and a bounded failure reason. The queue index begins with tenant, kind and availability. The current attempt replaces the preceding attempt's metadata. There is no full attempt ledger.
- `fixture_worker_scopes` holds allowed tenant/login pairs maintained by the database administrator. Migration creates no login, assignment or execution row.
- `scan_execution_events` is the append-only machine history. Human audit events require a user foreign key, so worker transitions have their own composite execution reference, attempt number, transition, database timestamp, restricted login and sanitized reason. A uniqueness constraint prevents repeating a transition for one attempt. Claims, reclaims, retries, completion, failure, exhausted recovery and source retirement are recorded in the same transaction as their state changes. Renewals and rejected operations produce no events. No lease token, raw content, credentials or scientific output is copied into events. The latest-attempt row plus these events preserves the transition sequence without a second attempt ledger.
- `scan_jobs.status` is the single lifecycle and terminal outcome. The job's start time records first claim, and completion time records terminal transition. Binding provenance remains separate and immutable. A completed simulation is an orchestration outcome only.

## Admission and idempotency

The [server setting](../backend/app/core/config.py) `VULNINTEL_FIXTURE_SIMULATION_ENABLED` defaults to false. Production rejects enablement. The admission service returns 403 for valid simulation requests while disabled, including retries. Legacy and ordinary bound scans remain available. Enabling the setting still requires a request-level opt-in. Disabling it leaves previously admitted work eligible under normal queue rules. To halt worker access, revoke the tenant assignment or worker membership and drain in-flight transactions.

The original insertion policy permitted an authorized runtime to attach metadata to an older pending binding. The revised policy requires the job and binding row versions to have the current PostgreSQL transaction ID (`xmin` compared to `pg_current_xact_id()::xid`), in addition to the existing actor, tenant, manual trigger and fixture checks. A direct historical insert was denied. This assumes normal top-level admission transactions. The trusted application enforces the server setting and explicit request intent. The database cannot independently attest the original HTTP payload if the runtime itself fabricates a fresh transaction.

Use the existing authenticated `POST /api/v1/organizations/{organization_id}/scan-jobs`. The caller must be an owner, admin, analyst or developer in the active organization. A request must explicitly choose manual fixture execution and pass the existing active-repository, commit, candidate, mode and version checks. Example request with a placeholder repository UUID.

```json
{
  "repository_id": "00000000-0000-0000-0000-000000000001",
  "commit_sha": "9c1f6c2190145637bfdbd59b631385b0923e545d",
  "trigger_type": "manual",
  "model": {"candidate": "graphcodebert_code", "version": "e12-original-v1", "mode": "code"},
  "execution": {"kind": "fixture_simulation", "idempotency_key": "fixture-request-001"}
}
```

Omitting `execution` or setting it to null leaves a bound job ineligible. Omitting both `model` and `execution` creates a legacy request. Historical jobs and cancelled jobs are excluded. Opt-in without a model, automatic triggers and other kinds return 422. Existing language checks remain in force. Python detection with insufficient compatibility evidence is sufficient for this synthetic orchestration exercise only. Scientific inference remains unavailable.

The [admission service](../backend/app/services/scan_queue.py) accepts 16–128 ASCII letters, digits, dots, underscores, colons or hyphens after the existing input whitespace normalization. Keys are case-sensitive. Only the SHA-256 of the key is stored. The request digest is SHA-256 of canonical UTF-8 JSON for the validated request with defaults, lowercase commit SHA and the idempotency key excluded. The canonical serializer sorts object keys, uses compact separators and preserves Unicode. Tenant and requester are separate components of the uniqueness boundary.

A PostgreSQL transaction-scoped advisory lock serializes the tenant/requester/key tuple before job creation. The unique constraint is a second guard. A hash collision in the advisory lock can serialize unrelated requests, while the exact tuple determines identity. Identical retries return HTTP 201 and the current representation of the same job, including terminal jobs. A changed payload with the same key returns 409. A different key, requester or tenant permits a distinct job. The job, binding, queue row, `scan.bound` and `scan.simulation_requested` events commit or roll back together. No raw key is returned. The response exposes kind, attempt, limit, availability and failure reason, with no worker identity or lease token.

## Worker authorization

The [queue service](../backend/app/workers/fixture_queue.py) requires a dedicated PostgreSQL engine. Future worker logins must be distinct, receive membership in the non-login `vulnintel_fixture_worker` group and have an explicit tenant assignment. The login identity comes from `session_user`, never from a supplied username or human Keycloak token. A connection pool must preserve that login identity. A shared login across workers defeats independent ownership.

The three static SECURITY DEFINER functions check group membership and tenant assignment on every call. Their owner, `vulnintel_queue_owner`, is a non-login role with no administrative privileges or RLS bypass. All use `pg_catalog, pg_temp` and qualified application objects. PUBLIC execution is revoked. The worker group has execution rights only. Worker logins cannot assume the owner or runtime role. The human runtime cannot call worker functions. Its scan-job UPDATE grant is limited to status and completion time with a restrictive pending-to-cancelled policy.

The effective column and membership audit confirmed the owner can read scope assignments and scoped execution and lifecycle fields. It can update only attempt, scheduling, lease and outcome fields and append machine events. It uses the existing membership helper for published RLS policies. For source checks it reads organization and repository identifiers and status. PostgreSQL requires a column UPDATE grant for row locking. Only the ID columns receive that grant, with restrictive policies denying actual writes. The runtime retains its existing tenant-scoped application grants and SELECT/INSERT on execution rows. Only the restricted definer appends events. Workers have no direct table or column access. Actual attempts to read protected fields, change jobs or repositories, create findings, alter events and assume the owner role were denied. The runtime was denied direct event access, execution updates and recovery calls.

## Transitions and fencing

| Current state | Operation and guard | Result |
|---|---|---|
| Pending without execution row | Claim | Excluded |
| Eligible pending | Claim when due and below attempt limit | Running with new lease and incremented attempt |
| Pending | Authorized cancellation | Cancelled, one audit event |
| Running | Current owner and valid lease renew | Running with extended expiry |
| Running | Current owner retries below limit | Pending, scheduled for retry |
| Running | Current owner completes or fails before expiry | Completed or failed |
| Running, expired | Claim with attempts remaining | Running with a fresh attempt and different lease |
| Running, expired and exhausted | Explicit expiry recovery for the exact exhausted lease | Failed with lease_expired |
| Pending, source inactive | Explicit retirement | Cancelled |
| Running, source inactive and expired | Explicit retirement | Failed with lease_expired |
| Running | Human cancellation | HTTP 409 |
| Terminal | Claim, retry, renewal, completion or cancellation | Rejected, no state change |

Claim orders due rows by availability and job ID, then locks the job and execution row using `FOR UPDATE SKIP LOCKED`. Each operation commits its own transaction. No transaction spans future computation. PostgreSQL `clock_timestamp()` determines due times and lease validity. Lease duration is 1–300 seconds, default 120. Retry delay is 0–300 seconds. The default maximum is three attempts. The generated lease UUID identifies the attempt and fences stale owners. Terminal and retry operations check the exact tenant, job, lease and session login after acquiring row locks. Expired ownership cannot publish a result. Recovery may mark only the exact expired final attempt failed, never successful. Failure reasons are limited to timeout, worker_error and lease_expired.

Cancellation uses one conditional pending-only UPDATE. When cancellation wins, claim skips the locked row and later excludes it. When claim wins, cancellation waits for the transaction and returns 409. An already-running job rejects cancellation even while completion is in progress. Duplicate cancellation returns 409 after the first success. The original binding remains intact.

### Recovery and source lifecycle

`FixtureQueue.recover_exhausted(org)` discovers at most one running, expired, exhausted attempt in the authorized tenant. It locks the job and execution rows with SKIP LOCKED, obtains the lease internally and calls the exact-lease expiry transition to revalidate status, expiry and attempt limit. The caller receives only a boolean. Two competing recovery calls produced one failure transition and one no-op. No saved claim is required. Reclamation below the attempt limit still issues a new lease.

Claims require an active organization and repository. Shared source row locks serialize eligibility checks with archival or suspension. Workers skip busy sources during discovery. A running attempt whose source becomes inactive cannot renew, retry or publish completion. Its valid owner may report failure. Once expired, an assigned worker can use `retire_ineligible(org)` to close one such attempt or cancel one blocked pending job. The machine event records the source reason. Exhausted expiry recovery remains available. Existing authorization controls historical reads. A suspended organization blocks normal workspace access until reactivation. If all scopes are revoked, an administrator must assign a replacement worker before recovery. The primitives do not schedule themselves.

Removing a worker's assignment denies subsequent claim, renewal, completion and recovery with SQLSTATE 42501. An authorized replacement can reclaim a non-exhausted attempt after expiry. Already committed outcomes remain final.

## Verification

On disposable PostgreSQL 16 and Redis 7, the final hardening run passed **129 backend tests** with zero failures or skips, including the prior 121 and eight added cases. One Starlette TestClient deprecation warning. The earlier frontend run passed 24 tests, TypeScript and ESLint. This review changed no shared frontend contract and did not repeat those checks.

The disposable harness supplied isolated loopback service URLs, `VULNINTEL_ENVIRONMENT=test` and a separate test-only `VULNINTEL_QUEUE_TEST_ADMIN_URL` for provisioning temporary worker logins. Never point that test variable at a retained database. The backend commands ran from `platform/backend`.

```powershell
python -B -m alembic upgrade 0003
# Seed an existing bound fixture job and capture the original rows and ACLs.
python -B -m alembic upgrade 0004
python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_fixture_queue.py tests/test_scan_repository_lock.py tests/test_commit_binding.py tests/test_foundation.py tests/test_model_registry.py tests/test_identity.py tests/test_frontend_memberships.py -m "not identity"
python -B -m alembic downgrade 0003
python -B -m alembic upgrade 0004
```

[Queue regressions](../backend/tests/test_fixture_queue.py) verified both admission settings, historical insert denial, duplicate creation, rollback, independent workers, delayed retries, stale and expired leases, concurrent recovery, source retirement, revocation, access denials and cancellation races. Rejected and rolled-back operations left no false events. A pre-existing bound job acquired no execution row. The final run recorded 45 machine events. Downgrade and re-upgrade preserved 46 jobs, 38 bindings, 181 human audit records and zero findings. Downgrade restored original grants and policies. Re-upgrade left all three new tables empty.

### Changed files

Paths are relative to `platform/`. The current 13-file inventory includes the original 12 files plus the server configuration.

- Modified `backend/app/api/system.py`, `backend/app/api/tenants.py`, `backend/app/core/config.py`, `backend/app/models/domain.py`, `backend/app/schemas/api.py`, `backend/app/workers/contracts.py`, `backend/tests/test_foundation.py` and `frontend/src/lib/api-types.ts`.
- Added `backend/alembic/versions/0004_fixture_execution.py`, `backend/app/services/scan_queue.py`, `backend/app/workers/fixture_queue.py`, `backend/tests/test_fixture_queue.py` and `docs/phase-4c2-1-execution-contract.md`.

From `platform/frontend`, the commands were `npm.cmd test -- --reporter=dot`, `npm.cmd run typecheck -- --incremental false` and `npm.cmd run lint`.

## Rollout and next boundary

Require separate approval, protected backups, a quiet window, confirmation of the local 0003 target and review of the two cluster-wide role names. Deploy the migration and matching API together. The updated readiness endpoint expects 0004. No persistent worker login or scope was provisioned.

Capture the repository root once in PowerShell. Keep FastAPI stopped during infrastructure recovery, backup and migration. Use the existing containers and check their health before proceeding.

```powershell
$root = (git rev-parse --show-toplevel)
if ($LASTEXITCODE) { throw 'Repository unavailable' }
$compose = Join-Path $root 'platform/infrastructure/docker/compose.yaml'
$backend = Join-Path $root 'platform/backend'
$py = Join-Path $backend '.venv/Scripts/python.exe'
docker --context desktop-linux compose -p vulnintel-phase2 -f $compose start postgres redis
if ($LASTEXITCODE) { throw 'Infrastructure startup failed' }
# Confirm PostgreSQL and Redis health before starting identity.
docker --context desktop-linux compose -p vulnintel-phase2 -f $compose start keycloak
if ($LASTEXITCODE) { throw 'Identity startup failed' }
```

Verify both connection targets, revision, role availability and record counts. Pause writes and take fresh custom-format dumps of both databases. Preserve role definitions without passwords and protect the ignored configuration separately. Check archive listings and compare host and container SHA-256 values. Before migration, rehearse restoration on an isolated disposable PostgreSQL 16 cluster with no persistent mounts. Recreate the required roles there and restore each archive into a new empty database using `pg_restore --exit-on-error --single-transaction`. Verify ownership, grants, RLS, revision, application counts and identity realm presence. Stop on any mismatch. Never restore into the persistent cluster during rehearsal.

Only after approval and successful rehearsal, use the following from the same PowerShell session.

```powershell
Push-Location $backend
try {
    & $py -B -m alembic current
    if ($LASTEXITCODE) { throw 'Revision check failed' }
    # Proceed only from verified 0003.
    & $py -B -m alembic upgrade 0004
    if ($LASTEXITCODE) { throw 'Migration failed' }
    & $py -B -m alembic current
    if ($LASTEXITCODE) { throw 'Revision check failed' }
} finally { Pop-Location }
```

Verify 0004, unchanged historical records and three empty queue tables. Start the matching API from the backend directory and check readiness, Keycloak authentication, tenant permissions, ordinary scans and disabled simulation admission. Verify inference remains unavailable.

Downgrade removes execution metadata, machine events, idempotency history, scope assignments and queue roles. Drain active attempts and export all three new tables and role assignments into protected storage before rollback. Revoke any separately provisioned worker memberships and coordinate the API rollback. Jobs, bindings, findings and human audits survive, but their execution history cannot be reconstructed from those records alone.

Phase 4C.2.2 should add the supervised simulation loop, heartbeat scheduler, expired-attempt recovery scheduling, worker credential provisioning and explicit simulated result handling. Running-job cancellation requires separate design. No scientific model qualification, vulnerability detection, score, confidence, finding or explanation follows from this contract.
