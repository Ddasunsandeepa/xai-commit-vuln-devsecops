# Local development and verification

Run commands from the repository root unless stated otherwise. Existing research Docker files are unchanged. Phase 2 uses ports 55432 and 56379, separate from the existing API at 8001. For an additional API instance use 8002.

## Infrastructure

Copy `platform/infrastructure/docker/.env.example` to `.env` in the same directory and choose distinct random local passwords. The agent already created ignored local configuration for this workspace; do not overwrite it blindly. Initialization creates the restricted runtime role only when the PostgreSQL volume is first initialized. Changing environment passwords does not rotate an existing role password.

```powershell
docker compose -f platform/infrastructure/docker/compose.yaml config --quiet
docker compose -f platform/infrastructure/docker/compose.yaml up -d --wait
docker compose -f platform/infrastructure/docker/compose.yaml ps
docker compose -f platform/infrastructure/docker/compose.yaml stop
```

Named volumes persist PostgreSQL data and Redis AOF. Do not remove volumes containing valued data. Shell initialization scripts must retain LF line endings; `platform/.gitattributes` specifies this.

## Backend

Copy `platform/backend/.env.example` to `.env` in that directory, using matching local credentials. Keep migration and runtime connection strings distinct. Local ignored files were generated without printing credentials during implementation.

```powershell
cd platform/backend
.venv/Scripts/python.exe -m pip install -r requirements.lock.txt
.venv/Scripts/python.exe -m alembic upgrade head
.venv/Scripts/python.exe -m alembic current
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8002
```

Settings and Alembic read the backend `.env` when launched here. Runtime sessions use only `VULNINTEL_DATABASE_URL`; Alembic requires `VULNINTEL_MIGRATION_DATABASE_URL`. Do not supply migration credentials to deployed API containers. Configuration fails at import when required infrastructure URLs are missing.

Swagger: `http://127.0.0.1:8002/docs`. Root and `/api/v1/health` are liveness; `/api/v1/ready` checks infrastructure. Capabilities accurately report absent inference and authentication configuration. No auth-disable option exists.

## OIDC integration

Use an external HTTPS OIDC provider, register an API resource/audience, enable an appropriate public authorization-code client with PKCE, and configure issuer/audience/trusted JWKS URL. API tokens must target this API and contain `iss`, `aud`, `sub`, `iat`, `exp`; optional email/name populate a local profile. Obtain an access token through your provider's supported flow and paste it into Swagger Authorize. Do not use an ID token as a substitute. No IdP instance or real IdP credentials were provisioned in this phase. Browser flows need an explicit `VULNINTEL_CORS_ALLOWLIST` JSON array. Signature validation uses trusted configured JWKS, never a token-supplied URL.

## API workflow

1. `GET /api/v1/me` provisions the authenticated local identity and returns its UUID.
2. `POST /api/v1/organizations` with `{"name":"Synthetic team","slug":"synthetic-team"}` creates the organization and owner membership atomically.
3. `GET /api/v1/organizations` lists only the caller's organizations.
4. Owners/admins create repositories under `/api/v1/organizations/{organization_id}/repositories` with name, provider, external_id and credential-free HTTPS url. GET collection/detail routes and POST `{repository_id}/archive` are available.
5. Owners/admins add preprovisioned user UUIDs via `/memberships`; owner/admin listing is available. Owner appointment is reserved to bootstrap.
6. `POST /scan-jobs` with repository_id, full 40/64-character hexadecimal commit_sha and optional trigger_type creates a pending record. GET collection/detail and POST `{scan_id}/cancel` are available. No execution happens.

All organization-relative paths above start `/api/v1/organizations/{organization_id}`. Lists accept `limit` (1?100, default 50) and `offset` (nonnegative), ordered by UUID. Errors use `{"error":{"code":"...","message":"..."}}`, with field locations for 422. Typical codes: 401 unauthenticated, 403 unauthorized, 404 missing scoped resource, 409 conflict, 422 invalid request, 503 unavailable. Responses never include issuer/subject or raw internal scan errors.

## Automated tests

Use only this isolated synthetic database, never a real customer or research dataset. Tests insert uniquely named synthetic organizations and retain them for inspection; repeated runs do not require deleting records.

```powershell
cd platform/backend
.venv/Scripts/python.exe -m pytest tests -q
.venv/Scripts/python.exe -m pytest tests -m "not integration" -q
.venv/Scripts/python.exe -m compileall -q app alembic tests
```

Integration tests require migrated PostgreSQL and running Redis; connection failures fail rather than silently skip. Tests verify restricted roles, migration revision, RLS, composite foreign keys, API authorization, pending/cancel lifecycle and context reset after commit/rollback on a one-connection pool. Test-only dependency overrides create synthetic principals. Separate JWT tests use generated RSA keys to exercise the real validation function with a mocked trusted-key fetch. External IdP network/login integration remains unverified.

For additional schema revisions use Alembic reviewable migrations. `alembic downgrade base` destroys the foundation tables and is appropriate only on a disposable database. Do not run it on retained development/customer data.
