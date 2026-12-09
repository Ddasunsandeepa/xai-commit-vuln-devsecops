# Platform implementation status

Verified 2026-12-09 (Asia/Colombo). Phase 2 foundation and Phase 3 self-hosted Keycloak integration are implemented and locally verified. Production identity deployment and interactive browser verification remain separate work.

| Capability | State |
|---|---|
| Modular FastAPI system and tenant routers | Implemented |
| PostgreSQL 16, Redis 7, named volumes, localhost ports, healthchecks | Running and healthy |
| Central settings and production validation | Implemented |
| Seven domain tables, UUIDs, constraints and indexes | Migrated |
| Alembic initial migration 0001 | Applied; current head; metadata drift check clean |
| Restricted runtime role, RLS and composite foreign keys | Implemented and tested against PostgreSQL |
| Transaction-local identity/tenant context | Commit and rollback pool reuse tested |
| JWT signature/issuer/audience/expiration validation | Implemented; synthetic RSA tests pass |
| Real self-hosted Keycloak login/JWKS integration | Verified with Authorization Code + PKCE and live FastAPI |
| Organization bootstrap and owner membership | Implemented and tested |
| Membership creation/listing and RBAC | Implemented and tested |
| Repository creation/list/get/archive | Implemented and tested |
| Scan pending/list/get/cancel | Implemented and tested |
| Model inference, dispatch workers, findings API | Planned; no fabricated predictions |
| Agentic analysis, language routing, CI integration, dashboard | Planned |

## Verification evidence

- `docker compose -f platform/infrastructure/docker/compose.yaml config --quiet`: exit 0.
- PostgreSQL and Redis: running, healthy; ports 127.0.0.1:55432 and 127.0.0.1:56379.
- `python -m alembic upgrade head`: successful initial application.
- `python -m alembic current`: `0001 (head)`.
- `python -m alembic check`: `No new upgrade operations detected.`
- `python -m pytest tests -q`: **15 passed, 1 warning**, 4.48 seconds. All integration cases used real PostgreSQL and synthetic data.
- Warning: installed Starlette deprecates its httpx TestClient adapter in favor of httpx2. Tests currently pass; dependency migration remains maintenance work.
- `python -m compileall -q app alembic tests`: successful before final documentation updates.
- Separate live Uvicorn startup on localhost:8002: root, health, capabilities, ready and OpenAPI all returned HTTP 200. Verification process stopped afterwards; the user's existing localhost:8001 process was not restarted.
- `git diff --check`: clean at review.
- Research source, datasets, reports, model files and frozen manifests were not modified or inspected for this implementation. Sealed allocation remained untouched.

The first PostgreSQL initialization failed due to CRLF shell line endings. The initialization script was converted to LF, an attributes rule added, PostgreSQL restarted and runtime-role initialization completed. No volumes were deleted.

## Changed application files

Modified existing user platform files:
- `platform/backend/app/main.py`
- `platform/backend/requirements.txt`
- `platform/backend/requirements.lock.txt`

Created:
- `platform/.gitignore`, `platform/.gitattributes`
- `platform/backend/.env.example`
- `platform/backend/alembic.ini`
- `platform/backend/alembic/env.py`
- `platform/backend/alembic/versions/0001_foundation.py`
- `platform/backend/app/core/config.py`
- `platform/backend/app/core/database.py`
- `platform/backend/app/core/auth.py`
- `platform/backend/app/core/redis.py`
- `platform/backend/app/models/domain.py`
- `platform/backend/app/schemas/api.py`
- `platform/backend/app/services/tenants.py`
- `platform/backend/app/api/system.py`
- `platform/backend/app/api/tenants.py`
- `platform/backend/pytest.ini`
- `platform/backend/tests/conftest.py`
- `platform/backend/tests/test_foundation.py`
- `platform/infrastructure/docker/compose.yaml`
- `platform/infrastructure/docker/init-runtime.sh`
- `platform/infrastructure/docker/.env.example`
- `platform/docs/phase-2-architecture.md`
- `platform/docs/local-development.md`
- `platform/docs/implementation-status.md`

Ignored local `.env` files were generated with distinct random passwords; values were not printed. PyJWT and cryptography dependencies were installed into the existing backend virtual environment, and its platform lock file refreshed. Existing Celery dependency was preserved but no worker was introduced. Root `.gitignore` and root `requirements.lock.txt` were already user changes and were left untouched. No commit or push was performed. Platform files remain untracked as they were at task start.

## Next phase

Real local OIDC integration is now verified (Phase 3 below). Next design a versioned inference adapter and worker contract with explicit input coverage, evidence type and explanation limitations. Recover and validate model artifacts under the research protocol before connecting inference. Do not open the sealed allocation as part of application integration.


## Phase 3 final implementation report

### Scope and architecture

Pinned Keycloak 26.8.2, based on official current patch release information, running at localhost:8180. PostgreSQL-backed identity state uses a separate database and restricted dedicated identity role on the existing PostgreSQL instance. Existing application volumes, schema migration 0001, memberships, RLS, Redis and port-8001 API process were preserved. No source research files, checkpoints, manifests, reports or sealed allocations were accessed or changed. No commit or push occurred.

Realm `vulnintel` has public client `vulnintel-web` with Authorization Code + mandatory PKCE S256 and API audience `vulnintel-api`. Password grant, implicit flow and service accounts are disabled for the browser client. Redirects/origins are exact loopback allowlists. API roles remain PostgreSQL memberships; global Keycloak claims grant no tenant privileges.

### Files modified

- `platform/backend/.env.example`
- `platform/backend/app/api/system.py`
- `platform/backend/app/core/auth.py`
- `platform/backend/app/core/config.py`
- `platform/backend/app/main.py`
- `platform/backend/pytest.ini`
- `platform/backend/tests/test_foundation.py` (valid synthetic token fixture now includes required access-token type; all original 15 cases retained)
- `platform/docs/local-development.md`
- `platform/docs/implementation-status.md`
- `platform/infrastructure/docker/.env.example`
- `platform/infrastructure/docker/compose.yaml`

### Files created

- `platform/backend/scripts/provision_identity.py`
- `platform/backend/scripts/identity_client.py`
- `platform/backend/scripts/verify_identity.py`
- `platform/backend/tests/test_identity.py`
- `platform/backend/tests/test_keycloak_integration.py`
- `platform/infrastructure/docker/keycloak/vulnintel-realm.json`
- `platform/docs/phase-3-identity-architecture.md`

Ignored local backend/infrastructure `.env` files were updated without committing credentials. Existing root `.gitignore` changes and untracked root `requirements.lock.txt` were user changes at task start and were left untouched. No dependency additions were required.

### Verification results

- Compose validation: exit 0.
- Keycloak: running, healthy; PostgreSQL: running, healthy; Redis: running, healthy.
- Dedicated identity provisioning repeated successfully with the existing volume; no database resets/deletions.
- Managed client/user reconciliation repeated successfully without deleting realm/users.
- Full suite: **37 passed, 1 warning in 8.27 seconds**. Includes the original 15 tests, 20 additional configuration/JWT/cache cases, and 2 real identity integration cases.
- Real PKCE tokens accepted by FastAPI without principal overrides; `/me`, organization creation, repository creation and pending scan creation succeeded. Second user denied before membership; viewer read allowed and scan creation forbidden; unrelated organization access denied.
- Real browser-client password grant rejected; missing PKCE redirected with `invalid_request` and no authorization code.
- Real ID token and malformed token rejected with HTTP 401; unauthenticated access rejected.
- Unit cases cover wrong issuer/audience/expiry/signature, missing claims, unsupported algorithm, ID-token type, local HTTP restrictions, JWKS outage, set-cache reuse, unknown-kid cooldown and rotation refresh.
- Live Uvicorn on localhost:8002: health/readiness passed, real PKCE access token accepted at `/me`, ID token rejected. Verification server was stopped afterwards; existing port-8001 process was not interrupted.
- Compile checks: successful. `git diff --check`: clean.
- Existing warning remains: Starlette's installed httpx TestClient adapter is deprecated. No test failures.

Capabilities deliberately reports `authentication=configured` separately from `authentication_integration=not_probed`. The latter does not claim that each capabilities request executed an identity flow; this report supplies the actual observed evidence.

### Security and limitations

Local HTTP is an explicit development/test exception limited to literal loopback hosts and forbidden in production. Issuer/JWKS must share an exact trusted origin and Keycloak realm path. Production still requires HTTPS and encrypted verified infrastructure. TLS verification was not disabled. Trusted local TLS and interactive-browser compatibility were not tested.

Access tokens require asymmetric signatures, issuer, audience, exp, iat, sub and `typ=Bearer`. JWKS is trusted configuration only, cached for 300 seconds with no indefinite per-key cache; the installed library applies a 30-second refresh cooldown. Unknown/invalid tokens fail closed; a key-service outage produces sanitized 503. Existing tokens are not immediately revoked on logout/disable; they expire after the configured short lifetime.

A failed diagnostic initially exposed a synthetic password in pytest argument output. Both synthetic passwords were rotated, helper tracebacks hidden, and real-token assertions rewritten to emit only method/path/status. Never use `--showlocals` or raw HTTP debug logging with real credentials. No secrets were added to tracked configuration or reports.

No inference, frontend, worker, agent integration, production IdP deployment, MFA rollout or production backup/restore verification is included. Detailed local startup/shutdown/recovery and exact commands are in `local-development.md`; trust boundaries, key rotation and logout are in `phase-3-identity-architecture.md`.

### Next phase

Design and implement a versioned inference-provider boundary and asynchronous scan execution contract, with coverage/explanation metadata and separately labeled function-level/commit-level evidence. Review checkpoint provenance and model readiness before enabling execution; application integration must not use the sealed research allocation.
