# Platform implementation status

Verified 2026-12-09 (Asia/Colombo). Phase 2 foundation, Phase 3 self-hosted Keycloak integration, and Phase 4A registry/contracts are implemented and locally verified. Production identity deployment and interactive browser verification remain separate work.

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


## Phase 4A final implementation report

### Implementation

An immutable operator-managed registry, separate commit/function inference contracts, deterministic language compatibility resolver, authenticated read-only catalog API, unavailable provider and future worker interface are implemented. No model loading/execution, queue consumer, upload endpoint, database migration or dependency addition was introduced. Existing scan jobs do not execute.

The source research snapshot is the exact commit in `platform/backend/app/intelligence/registry.v1.json` (`29d1307` short reference). The audit read only explicitly approved model metadata, six CodeJIT v3 development reports, two E10 development summaries and relevant source scripts; it did not recursively inspect research data or access held-out allocations, labels, patches, predictions or derived metrics.

### Actual inventory

- Six CodeJIT v3 configurations: CodeBERT/GraphCodeBERT times message/code/combined. Each has model/tokenizer metadata and no weights. Architecture is RobertaForSequenceClassification; GraphCodeBERT has no explicit graph inputs.
- Two Big-Vul CodeBERT directories: metadata/tokenizers present, weights absent.
- Fifteen unique serialized baseline files grouped into eight registry records; no pickle/joblib deserialization. Estimator contents, dependencies, features and deployment readiness remain unverified.
- Total: **16 registry records; zero inference-ready providers**.
- CodeJIT input length 256; tokenizer advertised limit 512; raw patch cap 32,768 bytes; nominal message budget 64 with dynamic reallocation. Recorded tuned thresholds: CodeBERT message 0.37, code 0.17, combined 0.14; GraphCodeBERT message 0.26, code 0.24, combined 0.20. These are retained metadata, not platform model/threshold selection.
- Big-Vul v3 script input length 256; exact checkpoint linkage/threshold unknown. Legacy recorded threshold 0.42000481486320496 has unverified checkpoint linkage; input/preprocessing unknown.
- No language-specific deployment validation is claimed. Function and commit targets stay separate; no probability averaging or calibrated-vulnerability claim exists.

Full exact paths, training provenance and unknowns are documented in `model-artifact-inventory.md` and internal registry configuration. Public responses omit internal paths and provenance artifacts.

### API

- `GET /api/v1/models?limit=50&offset=0`
- `GET /api/v1/models/{model_id}/versions/{model_version}`

Verified bearer authentication is required. The global catalog contains no tenant-owned records; no organization privileges are granted. Capabilities reports model registry and contracts implemented, language routing as compatibility-resolver-only, and inference unavailable. There are no public inference/model-upload endpoints.

### Files modified

- `platform/backend/app/main.py`
- `platform/backend/app/api/system.py`
- `platform/docs/implementation-status.md`

### Files created

- `platform/backend/app/api/model_registry.py`
- `platform/backend/app/intelligence/contracts.py`
- `platform/backend/app/intelligence/registry.py`
- `platform/backend/app/intelligence/registry.v1.json`
- `platform/backend/app/intelligence/approved-artifacts.v1.json`
- `platform/backend/app/intelligence/providers/base.py`
- `platform/backend/app/intelligence/routing/compatibility.py`
- `platform/backend/app/workers/contracts.py`
- `platform/backend/tests/test_model_registry.py`
- `platform/docs/phase-4a-model-registry.md`
- `platform/docs/model-artifact-inventory.md`
- `platform/docs/inference-contract.md`

All implementation changes are inside `platform/`. Nothing was committed or pushed. Scientific files and frozen manifests are unchanged.

### Verification

- Full suite: **66 passed, 1 warning in 11.23 seconds**. All original 37 cases pass; 29 synthetic registry/contracts cases added. No skipped tests in the final run.
- New coverage includes schema/immutability, duplicate identifier/version handling, malformed/unapproved/redirected artifact paths, missing and mismatched artifacts, language support/unknowns/preference conflicts, commit/function separation, unavailable outputs, UTF-8/file limits, coverage arithmetic and authenticated API redaction.
- Optional artifact tests use only temporary synthetic files and simulated path resolution; no model or research artifacts are opened by tests.
- Separate live Uvicorn instance: real Keycloak access token accepted at `/api/v1/models` (HTTP 200), 16 disabled records returned, internal artifact paths/checksums/provenance excluded. Missing token returned HTTP 401.
- Verification API stopped after testing. Existing localhost:8001 server and PostgreSQL/Redis/Keycloak services were preserved.
- Compile checks succeeded; `git diff --check` clean; no diff in scientific `src/`, `data/`, `reports/`, `models/` or root research requirements.
- Existing Starlette/httpx TestClient deprecation warning remains; no new dependencies were installed.

### Security controls and blockers

Exact artifact allowlists and normalized relative paths prevent arbitrary data inspection; operator checks reject symlink redirection even within the root. Registry loading/API never probe research paths. Metadata fingerprints are partial integrity evidence, not model provenance certification. All registry/model objects are immutable. No external download, remote code execution, unsafe deserialization, source transmission or raw-code logging exists in this phase. Input contracts reject excessive bytes/files and enforce distinct targets; unexecuted results cannot contain fabricated scores, measured coverage or predictions.

Remaining blockers: recover authentic weights; verify trusted hashes, label mapping, complete tokenizer dependencies and preprocessing replay; pin inference dependencies; establish language evidence; validate resource/cancellation behavior; design least-privilege worker policies, leases, retries, idempotency and persistence. The worker Protocol is not an execution implementation, and no worker privileges were granted.

### Local verification and Phase 4B

From the repository root:

```powershell
platform/backend/.venv/Scripts/python.exe -m pytest platform/backend/tests/test_model_registry.py -q --tb=short
platform/backend/.venv/Scripts/python.exe -m pytest platform/backend/tests -q --tb=short
```

For Swagger start a new API process from `platform/backend` using `.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8002`, then authenticate with the existing PKCE client. Full tests require the existing PostgreSQL/Redis/Keycloak services and synthetic identities. No new infrastructure setup or migration is required.

Recommended Phase 4B: verify and replay one pinned local CodeJIT candidate against approved development fixtures before enabling a local safetensors inference adapter. Measure coverage and execution costs without changing thresholds. Keep Big-Vul function evidence separate. Enable worker dispatch/persistence only after provider and tenant-worker isolation are verified. The sealed research allocation must not be used for platform integration.


## Phase 4B.1 final implementation report

Verified 2026-12-10 (Asia/Colombo). Recovery tooling is complete; authentic checkpoint recovery remains **blocked because no operator archive or recovered directory was supplied**. No authentic checkpoint was staged, loaded or replayed. No production inference or scan execution was enabled.

### Files modified

- `platform/.gitignore`: ignored recovery inputs/staging/reports and isolated inference environment.
- `platform/docs/implementation-status.md`: this evidence and outcome.

### Files created

- `platform/backend/app/intelligence/recovery/__init__.py`
- `platform/backend/app/intelligence/recovery/archive.py`
- `platform/backend/app/intelligence/recovery/verification.py`
- `platform/backend/app/intelligence/recovery/environment.py`
- `platform/backend/app/intelligence/recovery/trusted-evidence.v1.json`
- `platform/backend/scripts/checkpoint_recovery.py`
- `platform/backend/tests/test_checkpoint_recovery.py`
- `platform/inference-runtime/requirements.cpu.proposed.txt`
- `platform/docs/phase-4b1-checkpoint-recovery.md`
- `platform/docs/inference-runtime-setup.md`
- `platform/docs/development-replay-protocol.md`

Generated local environment/status JSON reports are under ignored `platform/.recovery-reports/`; no binary or recovery archive was added to Git. All implementation changes are inside platform. No commit/push occurred.

### Actual checkpoint and trust status

Phase 4B.1 audit snapshot. The selected model was `codejit-graphcodebert-code`, registry version `research-v3-29d1307`. At that audit, the original repository location had metadata and recovery input had yet to be supplied. Phase 4B.2 subsequently verified the staged authentic weights and ran isolated CPU and CUDA synthetic inference. Label approval, development replay and platform execution remain gated. [Phase 4B.2 report](phase-4b2-offline-inference.md)

Expected historical weight SHA256 from the approved E10-C development summary:
`e045bb03c82c60ebf85e9c29864e10c189d44ae26c0a9bcf05eeb7667b0dc6f7`.
Expected historical config SHA256:
`a4739183b428522b544fc891a84943308dd34b1bdf4ced8b08e823bf834076c7`.

The fixed evidence document records the exact audited Git commit, evidence path, source-script hashes and separate approved-local tokenizer fingerprints. No checksum was invented. A matching historical weight/config pair can link recovered bytes to the recorded checkpoint, but does not alone prove configuration compatibility, native loadability, numerical replay or platform approval.

### Verified source properties and unknowns

Approved sources only: `src/train_codejit_graphcodebert.py`, `src/train_codejit_codebert.py`, `src/run_codejit_large_baselines.py`, selected development config/report and E10-C development summary. No data rows, prediction files or held-out information were opened.

Original code-only pipeline: decompressed raw patch bytes, verified declared length and diff header; `raw[:32768].decode('utf-8', errors='replace')`; encode without added special tokens or tokenizer truncation; first 254 IDs plus BOS 0/EOS 2; maximum 256 model IDs. Common message budget 64 is unused by code-only mode. Dynamic batch-longest tokenizer padding supplies masks; PAD ID 1 is recorded. Padding side/mask defaults are not explicitly fixed in the source/config and need runtime parity checks. Positive score is float32 softmax column 1; historical prediction uses eval/no-gradient mode with CUDA FP16 autocast. Baseline threshold 0.50 and development-tuned threshold 0.24 remain distinct; no deployment threshold is activated.

Architecture/config identifies RobertaForSequenceClassification, 12 layers/heads, hidden size 768 and vocabulary 50,265. It omits explicit num_labels/id2label/label2id; training explicitly requests two labels, but checkpoint-specific mapping remains blocked. Generic labels also require attestation. No file edits to repair the original mapping are authorized. Complete-tokenizer checks and a safetensors header/offset/classifier-shape validator do not load tensors or certify native compatibility.

### Environment proposal and observations

Both inspected Python environments are Python 3.12.0 and lack torch/transformers/safetensors/tokenizers/numpy/huggingface-hub. Optional bounded native probing reports no installed runtime. NVIDIA MX150, driver 582.67 and 2,048 MiB were observed; CUDA wheel compatibility/toolkit/execution remain unverified.

Proposed isolated CPU pins, not installed: torch 2.14.1 (CPU index), Transformers 5.16.1, safetensors 0.8.0, tokenizers 0.23.1 and NumPy 2.2.6. Full transitive resolution/hash lock and compatibility are not verified. Saved Transformers 5.16.1 versus research requirements 5.18.0 and Docker Python 3.10 versus local Python 3.12 are provenance conflicts to resolve. No package installation, upgrade, virtual-environment creation or model download was performed. Detailed proposed commands and resource estimates are in `inference-runtime-setup.md`.

### Verification results

- Recovery tests plus prior suite: **97 passed, 1 warning in 12.68 seconds**; all existing 66 tests preserved and passing, 31 synthetic recovery cases added.
- Synthetic tests cover approved ZIP metadata, original unsafe filenames including Windows separators/NUL, traversal, duplicates/case conflicts, links, executables, unapproved artifacts, size/expansion limits, bounded central-directory parsing, exclusive staging, hashes, missing weights, missing trust, incomplete tokenizer, invalid config/mapping, safetensors header rejection, registry compatibility and promotion refusal.
- CLI `status`: explicit `blocked_no_operator_checkpoint_supplied` JSON report; no automatic source search.
- CLI `environment --probe-torch`: generated JSON reports in default and FastAPI environments; runtime unavailable, no installs.
- Compile checks succeeded. `git diff --check` clean. No changes to scientific src/data/reports/models, frozen manifests, research requirements, database schema, RLS or platform inference readiness.
- Existing Starlette/httpx TestClient deprecation warning remains; no test failure.

### Security and remaining blockers

Metadata preflight precedes extraction; exact file/layout allowlists, original-name validation, size/entry/expansion bounds, link/reparse rejection, descriptor identity checks, streaming copies and exclusive unique staging prevent ordinary archive traversal/overwrite attacks. No `extractall`, pickle/joblib deserialization, remote model code, model download, HTTP recovery endpoint or external AI service exists. Reports omit operator filesystem paths and terminal output is fixed status/IDs/reason codes. Partial failed staging is never approved. Hostile concurrent administrator mutation of local storage is outside this operator-tool threat model.

Blockers: authentic operator recovery input; matching trusted hashes; complete native-compatible tokenizer/model metadata; reviewed label attestation; complete pinned isolated dependencies; successful CPU load and exact preprocessing/numerical development replay. Inference loadability is `not_tested`, replay is false and platform approval is false even when synthetic artifact checks pass. The promotion function unconditionally refuses automatic approval.

### Exact next commands

From repository root, no new packages are required for the recovery CLI:

```powershell
python platform/backend/scripts/checkpoint_recovery.py status
python platform/backend/scripts/checkpoint_recovery.py environment --probe-torch
python platform/backend/scripts/checkpoint_recovery.py inspect-zip --archive 'C:\operator-selected\checkpoint.zip' --member-prefix best_model
python platform/backend/scripts/checkpoint_recovery.py stage-zip --archive 'C:\operator-selected\checkpoint.zip' --member-prefix best_model
python platform/backend/scripts/checkpoint_recovery.py hashes --stage-id recovery-REPLACE_WITH_RETURNED_32_HEX_ID
python platform/backend/scripts/checkpoint_recovery.py verify --stage-id recovery-REPLACE_WITH_RETURNED_32_HEX_ID
platform/backend/.venv/Scripts/python.exe -m pytest platform/backend/tests -q --tb=short
```

Paths/IDs above are operator placeholders, not existing recovered artifacts. The verify command returns exit 2 while readiness remains blocked. Operator directory staging is also documented. There is deliberately no load/replay/promote command yet.

Phase 4B.2 should recover authentic bytes, resolve mapping/environment provenance and implement a separately reviewed offline CPU load/replay tool using pre-approved synthetic and development fixtures only. No final held-out evaluation or production worker enablement belongs to checkpoint recovery.


## Phase 5A final implementation report

Verified 2026-12-10 (Asia/Colombo). The enterprise frontend foundation is implemented and verified against real FastAPI and Keycloak services. Model inference, worker execution and planned intelligence features remain disabled.

### Implementation and design

A local Next.js App Router application under `platform/frontend/` uses TypeScript, React, Tailwind CSS, owned shadcn-style Radix primitives, Lucide, TanStack Query, React Hook Form and Zod. The visual system is dark-first charcoal/forest with olive accents, compact tables, responsive navigation, accessible dialogs and useful loading/error/empty states. A session-only light theme is optional. No external fonts, analytics, generated vulnerability data or decorative stock imagery is used.

Implemented routes: login, overview, organizations, members, repositories/details, scans/details, model registry/details and settings. Findings, Explainability, AI investigation and CI/CD integrations are visibly Planned and non-interactive. Counts and model data are actual API responses; paginated overview counts use a lower-bound suffix where appropriate. Pending scans never receive fabricated outcomes.

### Authentication and authorization

Real Authorization Code + PKCE S256 uses the existing public `vulnintel-web` client. Tokens are server-side in Redis DB 1; the browser holds an opaque HttpOnly SameSite=Lax cookie only. Nonce/state/verifier are protected in an encrypted five-minute transaction cookie. The BFF allowlists actual routes, attaches server-held bearer tokens, limits request bodies to 64 KiB and checks Origin on POST. Session refresh uses a bounded Redis lease; expiry/logout clears cached tenant data. Backend JWT validation, RLS and role authorization remain authoritative.

Added narrow backend endpoint `GET /api/v1/me/memberships` exposes only the authenticated account's existing memberships for honest role-aware UI controls. It uses current_user validation, explicit user filtering, pagination and the existing RLS; no schema/policy changes. The backend regression tests verify unauthenticated rejection and cross-account isolation.

Keycloak development changes: exact callback `http://127.0.0.1:3100/api/auth/callback`, origin `http://127.0.0.1:3100`, and post-logout URI `http://127.0.0.1:3100/login`. All existing redirects are preserved; no wildcard, password grant, client secret or implicit flow was introduced. Managed client reconciliation was executed successfully against existing Keycloak without resetting users/realm.

### Files created and modified

New frontend project: `platform/frontend/` (exact file-by-file inventory is in `platform/docs/phase-5a-frontend.md`). This includes the reproducible package lock, safe env example, App Router pages/BFF/auth routes, generated OpenAPI response types, components/design system, security proxy and unit/browser tests. Generated .env.local, node_modules, .next and test artifacts are Git-ignored; no secrets are included in tracked files.

Other files:
- Modified `platform/backend/app/api/tenants.py`.
- Created `platform/backend/tests/test_frontend_memberships.py`.
- Modified `platform/infrastructure/docker/keycloak/vulnintel-realm.json`.
- Created `platform/docs/phase-5a-frontend.md`.
- Modified `platform/docs/local-development.md`.
- Modified `platform/docs/implementation-status.md`.

All authored changes are under platform. No research source, dataset, checkpoint, frozen manifest, experiment report or sealed test allocation was inspected/modified for frontend work. No ML dependency was installed. No commit, push or hosted Site publication occurred.

An unrelated root gitlink `xai-commit-vuln-devsecops` appeared as deleted during execution (mode 160000, prior reference b88c5d7). This was not an authored change and was left untouched; it must not be included accidentally in a future platform commit.

### Dependency changes

New isolated npm project, exact versions and integrity/resolution metadata in package-lock.json. Key versions: Next 16.5.1, React/React DOM 19.3.1, TanStack Query 5.108.7, Tailwind 4.3.5, Radix 1.8.4, Lucide 1.89.0, RHF 7.93.0, Zod 4.6.7, openid-client 6.9.1, jose 6.3.1 and Redis client 6.4.0. Test tooling includes Vitest 5.1.2, Testing Library and Playwright 1.65.2. Prettier formats owned frontend source. No Python backend dependencies changed.

### Verification results

- `npm run lint`: passed with no lint findings.
- `npm run typecheck`: passed.
- `npm test`: **22 passed** in 2.30 seconds.
- `npm run build`: successful production compilation, type validation and dynamic App Router output.
- `npm audit --omit=dev`: **0 vulnerabilities reported** at verification time.
- Backend suite: **99 passed, 1 pre-existing Starlette/httpx deprecation warning**, 10.83 seconds. All previous 97 tests remain passing.
- Real Chrome/Playwright workflow on the final production build: **1 passed in 7.5 seconds**. Verified protected navigation, interactive Keycloak sign-in, org creation/switch, repository registration, pending scan creation/cancellation, actual model metadata, desktop/mobile navigation/layout, HttpOnly/SameSite cookie, no localStorage token storage, local logout and subsequent protected-navigation rejection.
- Desktop overview, mobile overview and login screenshots were visually inspected; artifacts are ignored under `platform/frontend/test-results/visual/` and show only synthetic QA records.
- `git diff --check`: clean. Env files, node_modules, build and browser artifacts confirmed ignored.

Windows sandbox blocked child-process creation during the initial Vitest/build attempt (EPERM); the approved worker-enabled rerun passed. Browser QA caught a legitimate Origin failure on a no-referrer form logout. Logout was corrected to a strict same-origin fetch without weakening CSRF validation; the complete browser flow then passed. npm emits a support/deprecation notice for the installed ESLint 9 version, though lint passes with the pinned Next configuration. Playwright emits only a color-environment warning; no browser test failure remains.

### Security controls and limitations

Server-only tokens and env settings; bounded session lifetimes and refresh leases; PKCE/state/nonce/signature validation; explicit trusted endpoints; HTTP-only cookies; strict same-origin writes; fixed-target API allowlists; streamed request-size limits; safe error messages; nonce-based CSP, no-referrer, frame denial, nosniff and permissions restrictions. No CORS relaxation of the FastAPI API was required. DEPLOYMENT_ENV=production rejects local HTTP exceptions and requires HTTPS/rediss. Production Redis authentication/TLS, backups, rate limits and deployment review remain operator work.

The browser test verifies local session invalidation and initiation of Keycloak end-session; completing Keycloak's optional SSO confirmation is not asserted. Archival/member UI actions are wired to real endpoints and backend-tested, but not separately exercised in the initial browser workflow. A larger paginated repository picker, automated API type regeneration, persisted theme, additional browser/screen-reader review and locale preferences remain follow-up work. No model readiness or calibrated probability claim is made.

### Startup commands

Existing PostgreSQL, Redis and Keycloak remain running. Existing unrelated services on ports 3000 and 8001 were preserved. Temporary owned frontend 3100 and updated backend 8002 verification processes are stopped at handoff.

Terminal 1:

```powershell
cd platform/backend
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8002
```

Terminal 2:

```powershell
cd platform/frontend
npm ci
npm run dev
```

Use the already prepared ignored .env.local, or create it from the safe example and set a fresh random session secret. Open `http://127.0.0.1:3100`. For a fresh workstation also reconcile Keycloak using the documented identity_client.py command. Further exact setup/testing commands and all files are documented in `phase-5a-frontend.md`.

Next phase: extend browser coverage for team/repository administration and large-workspace UX, then integrate only verified model providers when Phase 4B.2 is authorized and complete. No frontend work authorizes use of the sealed research allocation.
