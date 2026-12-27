# Phase 4C.1 repository locking correction

27 December 2026. **Phase 4C.1 passed live operational acceptance for the local synthetic fixture.** The persistent development database and updated API are on revision 0003. The original developer failure on 0002 is recorded below.

## Persistent rollout and live acceptance

The approved rollout used the existing `vulnintel-phase2` project on `desktop-linux`. PostgreSQL and Redis retained their named volumes. Keycloak retained its realm mount and separate identity database. The `vulnintel_migrator` account owned the application database and could create the dedicated role. Revision 0002 was confirmed and the cluster role name was absent. The API process tree was identified from the loopback listener, executable and command line before stopping it. PostgreSQL, Redis, Keycloak and Next.js stayed running.

The original protected archives passed SHA-256 and `pg_restore --list` checks. The application data matched the original backup. Three identity tables had changed, so fresh archives were written under `%LOCALAPPDATA%\VulnIntel\backups\pre-0003-20261227-175530`. The original backups were preserved. Both new archive listings passed and container and host hashes matched. Configuration and role/grant metadata were separately protected with Windows current-user DPAPI and verified by round trip. No restore was performed.

| Pre-migration archive | Bytes | SHA-256 |
|---|---:|---|
| vulnintel.dump | 42,471 | `e3332b84cd051f6905ad67eb35e5fae542f353e5e950bf21174fc40c7a4b7f9c` |
| vulnintel_identity.dump | 259,810 | `bfbf9423759d7368f46fb4e122febf94e4c60e7855415eee9808db4a8525555f` |

The persistent `alembic upgrade 0003` committed successfully. All four existing jobs, one binding and 17 audit records matched their pre-migration values. Existing policies and table grants matched. The function owner, definer mode, search path, execution ACL, column privileges, role restrictions and restrictive policy were verified. The runtime retained SELECT and INSERT only on bindings. A call without tenant context returned false.

After restarting FastAPI, health, readiness, capabilities, Keycloak discovery and frontend login returned HTTP 200. Database and Redis checks were true. Capabilities reported inference unavailable and scan execution planned.

Bob authenticated through Keycloak as a developer in **Phase 4C.1 acceptance**. His code-only `graphcodebert_code` / `e12-original-v1` request for the authorized fixture returned 201. Job `2c20cbbb-a786-43dc-b1fc-2de9ffb34da9` was pending with exactly one binding and one `scan.bound` event attributed to Bob. The independent canonical serialization matched the expected digest `cffaed7144ab915cf1c52aca4d396e1ea8dd3960c016df58d10b3a07beb13d81`. The stored model pins matched the reviewed metadata. Chrome confirmed the pending job details, Python, insufficient language evidence, verified development profile, unavailable deployment, disabled inference and awaiting-eligible-executor state.

Bob's root request returned 422 and archive request returned 403. The fixture remained active and rejected operations added no jobs, bindings or audit rows. The legacy request returned 201 with null binding and one `scan.created` event. Both new jobs were cancelled through the API after pending-state verification. The original binding provenance remained identical and the earlier owner records remained readable. Findings remained at zero.

The rollout's first live Keycloak run passed both tests with one existing TestClient deprecation warning. The first Playwright run passed its single browser workflow. No rollout retries were needed. The earlier bootstrap browser timeout and successful retry predate this rollout. The additional Chrome check verified the bound job through Bob's actual browser session. No manual acceptance step remains for this scope.

## Failure and cause

At baseline `ff07adc`, Alice could submit a bound scan. Bob could read the active fixture but received HTTP 404 for both the valid commit and the root commit. The application used `SELECT ... FOR UPDATE` on repositories. PostgreSQL applies the repository update policy to that locking read. The policy permits owners and administrators only. The original tests exercised successful creation as an owner, viewer denial and mocked persistence. They never exercised successful submission under developer or analyst RLS.

Disposable PostgreSQL 16 reproduced the issue using the restricted runtime identity. Developers and analysts each saw one row on an ordinary read, zero on the locking read and HTTP 404 on submission. The owner received 201.

## Correction and authorization

[Migration 0003](../backend/alembic/versions/0003_scan_repository_lock.py) creates `public.app_lock_scan_repository(uuid, uuid)`. It returns a boolean and uses static SQL, fully qualified application objects and `search_path = pg_catalog, pg_temp`. It requires the current tenant, active actor and organization, an authorized scan role and the exact organization/repository pair. Missing, unauthorized and mismatched requests cannot acquire a lock.

The function uses `FOR SHARE OF r`. Concurrent scan readers can share the lock. Archiving changes the repository row and conflicts with that lock. The [tenant service](../backend/app/services/tenants.py) then reads the repository through normal runtime RLS with `populate_existing` to refresh cached state. [Scan creation](../backend/app/api/tenants.py) checks the refreshed status and returns 409 for an archived repository. Both scan paths use the same transaction through job, binding and audit writes. A plain read would allow an archival race. An advisory lock would require every writer to follow the same convention.

The definer is a dedicated cluster role, `vulnintel_scan_locker`, with no login, memberships, administrative rights, inheritance or RLS bypass. The migrator must own the repository table and have authority to create the role and transfer function ownership. The runtime cannot assume that role. Function execution is revoked from PUBLIC and granted to `vulnintel_runtime` apart from the owner's inherent rights.

PostgreSQL requires an UPDATE privilege on at least one column for a locking read. The new role has column-level UPDATE on repository ID only, limited column reads, schema usage and execution of the existing actor and membership helpers. Two policies apply only to that role. One permits the required tenant-scoped locking visibility. The restrictive policy rejects every actual update, including when the actor is an owner. The existing policies, runtime grants and table-level privileges remain intact. No repository modification right was added to a user or runtime role.

## Disposable verification

PostgreSQL 16 and Redis 7 ran on separate random loopback ports. The selected test suite used the restricted runtime role with synthetic principals. The live API, live identity service and persistent records were outside the test run.

```powershell
# platform/backend, with disposable service URLs supplied to the test process
python -B -m alembic upgrade 0002
python -B -m alembic upgrade 0003
python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_scan_repository_lock.py tests/test_commit_binding.py tests/test_foundation.py tests/test_model_registry.py tests/test_identity.py tests/test_frontend_memberships.py -m "not identity"
python -B -m alembic downgrade 0002
python -B -m alembic upgrade 0003
```

**109 passed**, including nine new cases. One existing Starlette TestClient deprecation warning. No frontend files changed. The [regressions](../backend/tests/test_scan_repository_lock.py) verified the following.

- Owner, admin, analyst and developer each received 201 for bound and legacy scans. Pending states, requester, tenant-specific digest, one binding and one `scan.bound` event were checked. Legacy requests had null binding and one `scan.created` event.
- Root, candidate, mode and version validation reached their expected errors. Archived repositories returned 409. Unauthenticated, viewer, outsider, cross-tenant and missing or mismatched context checks failed closed. Rejections left no partial records.
- Developer and analyst repository updates affected zero rows and archive requests returned 403. Runtime binding UPDATE, DELETE and TRUNCATE were denied. The function ACL, owner, search path and role restrictions passed. A separate disposable owner-context check under the locker role confirmed that an actual repository update was denied.
- Two independent PostgreSQL sessions used bounded lock and statement timeouts. `pg_blocking_pids` confirmed the waiting transaction. Scan-first committed the job, binding and audit before archival. Archive-first returned 409 after commit even with an ORM-cached active row. Rollback released the lock, allowed archival and left no partial scan writes.
- Downgrade removed the function, its dedicated policies, grants and role. All 12 jobs, six bindings and 70 audit rows survived downgrade and re-upgrade unchanged. Original policy definitions, table ACLs and runtime role attributes matched the baseline.

## Historical rollout and rollback reference

The current development environment is already on **0003**. The commands below document the completed upgrade from 0002. Do not repeat them against the current database. For a future upgrade, verify the target and backup first.

Confirm a current protected backup, the exact local target, revision 0002, absence of a conflicting cluster role and a quiet write window. Use the existing migration identity. The new role name is cluster-wide. Stop if the name already exists. The updated API requires 0003. The prior API still has the developer defect even when the new function exists.

```powershell
# Repository root. Verify the original development target before stopping the API.
$c = 'platform/infrastructure/docker/compose.yaml'
$target = docker --context desktop-linux compose -p vulnintel-phase2 -f $c exec -T postgres psql -X -At -v ON_ERROR_STOP=1 -U vulnintel_migrator -d vulnintel -c "SELECT current_database(),current_user,version_num FROM alembic_version; SELECT rolname FROM pg_roles WHERE rolname='vulnintel_scan_locker';"
if ($LASTEXITCODE -or $target -ne 'vulnintel|vulnintel_migrator|0002' -or @($target).Count -ne 1) { throw 'Expected the original 0002 target with no locker role' }
# Stop only the confirmed local API process tree using its current launcher PID.
# Resolve the current listener and its virtual-environment launcher.
$lines = @(netstat.exe -ano -p tcp | Where-Object { $_ -match '^\s*TCP\s+127\.0\.0\.1:8002\s+\S+\s+LISTENING\s+\d+\s*$' })
if ($LASTEXITCODE -or $lines.Count -ne 1) { throw 'Unexpected API listeners' }
$pidOnPort = [int]$lines[0].Trim().Split(' ')[-1]
$worker = Get-CimInstance Win32_Process -Filter "ProcessId=$pidOnPort"
$parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($worker.ParentProcessId)"
$exe = (Resolve-Path platform/backend/.venv/Scripts/python.exe).Path
$api = if ($parent.ExecutablePath -eq $exe) { $parent } else { $worker }
if ($api.ExecutablePath -ne $exe -or $api.CommandLine -notmatch 'uvicorn app.main:app' -or $api.CommandLine -notmatch '8002' -or $worker.CommandLine -notmatch 'uvicorn app.main:app') { throw 'Unexpected API process' }
taskkill.exe /PID $api.ProcessId /T /F
if ($LASTEXITCODE) { throw 'API stop failed' }
Set-Location platform/backend
.\.venv\Scripts\python.exe -m alembic current
if ($LASTEXITCODE) { throw 'Revision check failed' }
.\.venv\Scripts\python.exe -m alembic upgrade 0003
if ($LASTEXITCODE) { throw 'Migration failed' }
.\.venv\Scripts\python.exe -m alembic current
if ($LASTEXITCODE) { throw 'Revision check failed' }
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8002 --no-access-log
```

If rollback is approved, stop the updated API, run `python -m alembic downgrade 0002` from the backend virtual environment and start the previously deployed API version. The new API cannot create scans without the function and expects 0003 for readiness. Rollback preserves the binding data but restores the earlier developer defect.

The completed verification used `/api/v1/ready` and `/api/v1/capabilities` and Bob's login at `http://127.0.0.1:3100`. The **Phase 4C.1 acceptance** organization and **Phase 4C.1 fixture** repository used commit `9c1f6c2190145637bfdbd59b631385b0923e545d` in code mode. Root commit `0418c5306f18245d2bf0933eac74ae7e611607ca` returned 422. Preserve the original owner job and developer failure evidence.

Production inference remains disabled. This acceptance covers only the synthetic fixture, not deployment qualification or asynchronous execution. Phase 4C.2 requires separate approval.
