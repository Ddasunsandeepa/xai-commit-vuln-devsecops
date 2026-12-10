# VulnIntel AI

### Explainable vulnerability intelligence for commit-level DevSecOps analysis

VulnIntel AI is a final-year research project investigating transformer-based vulnerability prediction, input coverage, metadata dependence, and explanation reliability. The repository brings together the scientific experiments and a multi-tenant application for managing organizations, repositories, scan requests, and model evidence.

**Research title:** *An Explainable Transformer-Based Vulnerability Intelligence Framework for Commit-Level Analysis in DevSecOps Pipelines.*

> **Current status:** The authenticated platform and frontend are implemented. Model registration and checkpoint recovery tooling are available. Model inference, background scan execution, and automated security findings remain disabled. This is a research prototype, not a production-certified vulnerability detector.

[Research and evidence](#research-and-evidence) ? [Architecture](#architecture) ? [Local development](#local-development) ? [Verification](#verification) ? [Documentation](#documentation)

## Research and evidence

The research examines both predictive performance and the limits of the evidence a model actually receives. Activities include structural and TF-IDF baselines, CodeBERT and GraphCodeBERT experiments, input ablations, truncation audits, hunk-aware patch selection, and preliminary explainability studies.

### Two distinct prediction tasks

| Research track | Analysis unit | Prediction target | Intended role |
| --- | --- | --- | --- |
| **CodeJIT** | Commit | Historically inferred vulnerability-contributing commit labels | Commit-level research evidence |
| **Big-Vul** | Function | Function vulnerability labels | Separate supporting function-level evidence |

These targets are not interchangeable. Their scores must not be averaged or described as equivalent security assessments. A model score is not a confirmed vulnerability probability unless an appropriate calibration study supports that interpretation.

### Reliability investigations

- **E07 ? Input ablations:** message-only, code-only, and combined transformer inputs.
- **E08 ? Truncation:** information lost under the model's byte and token budgets.
- **E09 ? Patch selection:** prefix and hunk-aware representations, with paired comparisons.
- **E10-A ? Message sensitivity:** exploratory token-masking interventions.
- **E10-B ? Metadata dependence:** interventions on commit-message conventions and repository-associated patterns.
- **E10-C ? Code visibility:** changed-line visibility and masking within the model's observed input.

These studies concern model behavior and development evidence. They do not establish ground-truth vulnerable-line localization, causal defect explanations, or production performance. Historical result files can differ across research snapshots; cite an exact artifact and Git revision rather than treating conversation summaries as the experiment record.

### Research protection

The **385-commit CodeJIT held-out allocation remains sealed**. Its labels, patches, predictions, and derived metrics must not be used for application development, model selection, threshold tuning, or integration testing.

Scientific scripts, experimental outputs, checkpoints, and frozen manifests are maintained separately from application engineering. Platform tests use synthetic fixtures and synthetic application accounts. Retraining, partition changes, checkpoint replacement, and final held-out evaluation require separate research authorization.

## Implemented capabilities

| Area | Current implementation |
| --- | --- |
| Identity | Self-hosted Keycloak; Authorization Code with PKCE S256; verified JWT authentication |
| Multi-tenancy | Organizations, memberships, role-based authorization, PostgreSQL row-level security and cross-tenant constraints |
| Repositories | Registration, listing, details, and authorized archival |
| Scan requests | Creation, listing, inspection, and pending cancellation; **no execution** |
| Model registry | Authenticated, immutable versioned metadata; availability and readiness reported separately |
| Recovery tooling | Operator-controlled archive inspection, isolated staging, hash/configuration checks, and environment reports |
| Frontend | Responsive dark-first console, organization switching, role-aware controls, model details, and explicit unavailable states |
| Browser sessions | Server-side tokens in Redis; opaque HTTP-only browser cookie; tenant cache clearing |

### Model availability

The documented registry contains **16 candidates**: eight transformer candidates and eight serialized baseline groups. The baseline groups account for 15 unique pickle files, including shared preprocessing artifacts.

In the last documented local inventory, transformer metadata/tokenizers were present but trained weights were missing. Serialized baselines were present but were not deserialized or certified for inference. **No registered provider is inference-ready.**

The selected recovery target is the authentic CodeJIT GraphCodeBERT code-only v3 checkpoint. Recovery remains blocked until an operator supplies the original archive or recovered directory. File presence, matching integrity checks, configuration compatibility, native loadability, development replay, and platform approval are separate gates.

See the [model artifact inventory](platform/docs/model-artifact-inventory.md) and [checkpoint recovery workflow](platform/docs/phase-4b1-checkpoint-recovery.md). Availability is an audited snapshot, not an automatic filesystem probe or deployment approval.

## Architecture

The application is a modular monolith with explicit boundaries for future inference providers and workers.

```mermaid
flowchart LR
    Browser[Browser console] --> Web[Next.js frontend and same-origin BFF]
    Web --> Identity[Keycloak identity provider]
    Web --> Sessions[(Redis server sessions)]
    Web --> API[FastAPI application]
    API --> Database[(PostgreSQL with RLS)]
    API --> Registry[Versioned model metadata]
    Operator[Operator recovery CLI] --> Staging[Isolated checkpoint staging]
    API -. planned .-> Worker[Tenant-authorized scan workers]
    Worker -. planned .-> Inference[Verified local inference providers]
```

Keycloak manages identity; PostgreSQL memberships remain authoritative for organization roles. The browser does not hold bearer tokens in localStorage or sessionStorage. Frontend API calls pass through an allowlisted same-origin backend-for-frontend (BFF), while FastAPI independently enforces authentication and tenant authorization.

Runtime database privileges are separated from migration privileges. Request transactions carry tenant context, and composite foreign keys prevent cross-tenant resource relationships. Recovery scripts are operator-only tools, not upload or inference endpoints.

### Technology stack

| Layer | Technologies |
| --- | --- |
| Research | Python, Git/PyDriller extraction, scikit-learn, SHAP, CodeBERT, GraphCodeBERT |
| Backend | FastAPI, Pydantic, SQLAlchemy, psycopg, Alembic |
| Infrastructure | PostgreSQL 16, Redis 7, Keycloak, Docker Compose |
| Frontend | Next.js App Router, React, TypeScript, Tailwind CSS, owned shadcn-style/Radix components, Lucide |
| Client state and forms | TanStack Query, React Hook Form, Zod |
| Verification | pytest, Vitest, Testing Library, Playwright |

Application and research dependencies are separate. Checkpoint loading is intended for a dedicated inference environment; no ML runtime is required to run the frontend or recovery metadata tooling.

## Repository layout

```text
.
??? src/                         # Scientific preprocessing, training and analysis scripts
??? reports/                     # Preserved research evidence and experiment artifacts
??? models/                      # Available model metadata and serialized baselines
??? data/                        # Research inputs; availability depends on local preparation
??? literature/                  # Research literature and evidence material
??? docker/                      # Historical research execution environment
??? platform/
    ??? backend/
    ?   ??? app/                 # API, authorization, data models and intelligence contracts
    ?   ??? alembic/             # Database migrations
    ?   ??? scripts/             # Identity provisioning and operator tooling
    ?   ??? tests/               # Synthetic unit and infrastructure integration tests
    ??? frontend/                # Next.js console, BFF, authentication and frontend tests
    ??? infrastructure/docker/   # Application PostgreSQL, Redis and Keycloak services
    ??? inference-runtime/       # Proposed isolated inference dependency configuration
    ??? docs/                    # Architecture, protocols, inventories and implementation status
```

Research datasets and trained transformer weights are not guaranteed to be available from a Git checkout. Do not infer artifact completeness from the presence of configuration files or reports.

## Local development

The commands below use **PowerShell** and are run from the repository root unless stated otherwise. For Linux/macOS, adapt virtual-environment executable paths. Detailed setup and recovery procedures are in the [local development guide](platform/docs/local-development.md).

### Prerequisites

- Python 3.12 for the locally verified application environment.
- Node.js 24 LTS and npm for the frontend.
- Docker Desktop or a compatible Docker Engine with Compose v2.
- Available localhost ports listed below.

| Service | Local address |
| --- | --- |
| Frontend | `http://127.0.0.1:3100` |
| FastAPI | `http://127.0.0.1:8002` |
| Swagger | `http://127.0.0.1:8002/docs` |
| Keycloak | `http://127.0.0.1:8180` |
| PostgreSQL | `127.0.0.1:55432` |
| Redis | `127.0.0.1:56379` |

Use `127.0.0.1` consistently for the registered local authentication flow. Ports 3000 and 8001 are deliberately not required by the new console setup.

### 1. Prepare application dependencies and configuration

On a fresh checkout, create the backend environment and install its application lock file. Skip environment creation if a working environment already exists.

```powershell
python -m venv platform/backend/.venv
platform/backend/.venv/Scripts/python.exe -m pip install -r platform/backend/requirements.lock.txt
```

Prepare these ignored local configuration files from their examples **only when the destination does not already exist**:

| Example | Local destination |
| --- | --- |
| `platform/infrastructure/docker/.env.example` | `platform/infrastructure/docker/.env` |
| `platform/backend/.env.example` | `platform/backend/.env` |
| `platform/frontend/.env.example` | `platform/frontend/.env.local` |

Replace every password placeholder with a distinct random local value. The backend migration/runtime URLs must match the corresponding PostgreSQL credentials. Set a cryptographically random frontend `SESSION_SECRET` of at least 32 characters. Keep existing local secrets intact; never commit or print them in shared output.

The frontend uses Redis logical database 1 for sessions; the backend uses database 0. The examples describe local development and are not production deployment presets.

### 2. Start infrastructure and apply migrations

```powershell
docker compose -f platform/infrastructure/docker/compose.yaml config --quiet
docker compose -f platform/infrastructure/docker/compose.yaml up -d --wait postgres redis

Push-Location platform/backend
.venv/Scripts/python.exe -m alembic upgrade head
Pop-Location
```

### 3. Provision the local identity provider

```powershell
platform/backend/.venv/Scripts/python.exe platform/backend/scripts/provision_identity.py
docker compose -f platform/infrastructure/docker/compose.yaml up -d --no-recreate --wait keycloak
platform/backend/.venv/Scripts/python.exe platform/backend/scripts/identity_client.py
```

Provisioning prepares the dedicated identity database and reconciles the managed clients and synthetic development users without resetting application volumes. Review existing conflicting OIDC settings rather than overwriting them. The registered frontend callback is `http://127.0.0.1:3100/api/auth/callback`.

Database initialization scripts run only on new PostgreSQL volumes. Editing environment passwords does not rotate existing database or administrator credentials. Follow the documented recovery procedure instead of deleting volumes.

### 4. Run the backend and frontend

**Terminal 1 ? backend:**

```powershell
cd platform/backend
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8002
```

**Terminal 2 ? frontend:**

```powershell
cd platform/frontend
npm ci
npm run dev
```

Open **http://127.0.0.1:3100**, continue with Keycloak, and use a provisioned local development account. Account passwords remain in ignored operator configuration. The first authenticated `/me` request provisions a local identity; organization membership determines subsequent access.

For a production-build check, use `npm run build` followed by `npm run start` instead of the frontend development server. This does not make the local configuration production-ready.

## Verification

### Backend

```powershell
platform/backend/.venv/Scripts/python.exe -m pytest platform/backend/tests -q --tb=short
```

The full suite requires migrated PostgreSQL, Redis, Keycloak, and the synthetic identities. Dependency-independent cases can be selected explicitly:

```powershell
platform/backend/.venv/Scripts/python.exe -m pytest platform/backend/tests -m "not integration and not identity" -q
```

### Frontend

From `platform/frontend`:

```powershell
npm run lint
npm run typecheck
npm test
npm run build
npm audit --omit=dev
```

With the backend, frontend, and identity infrastructure running:

```powershell
npm run test:browser
```

The Playwright configuration uses an installed Chrome executable path specific to the verified workstation. Configure an approved browser path on another machine. Do not enable token, credential, HAR, or trace logging during real authentication tests.

The [implementation status](platform/docs/implementation-status.md) records the most recent documented verification on **10 December 2026**: **99 backend tests, 22 frontend unit tests, and one real-browser workflow passed**, alongside lint, type checking, and a production build. These are recorded outcomes, not a claim that tests have been rerun whenever this README is opened.

## Security and deployment boundaries

- Bearer tokens remain server-side; browser session cookies are HTTP-only and use secure transport when HTTPS is configured.
- JWT validation, organization membership checks, RLS, and tenant-scoped constraints remain server-side security boundaries. UI visibility is not authorization.
- Frontend writes require a matching Origin. The BFF forwards only approved API routes and applies input-size limits.
- A nonce-based Content Security Policy, frame denial, no-referrer, nosniff, and browser permission restrictions are configured.
- Local HTTP exceptions are explicit and limited to loopback development. Production requires HTTPS, protected Redis connections, managed secrets, and additional operational review.
- Checkpoint recovery accepts only explicitly supplied operator inputs, uses isolated ignored staging, and never automatically enables a provider. Arbitrary pickle/joblib deserialization and pretrained checkpoint substitution are not part of that workflow.

The prototype does not establish production readiness, calibrated risk estimates, validated multilingual detection, or immediate token revocation after identity-provider logout. See the identity and frontend documentation for session lifetime and SSO confirmation limitations.

## Documentation

| Guide | Purpose |
| --- | --- |
| [Implementation status](platform/docs/implementation-status.md) | Phase history, exact files, verification evidence, and known limitations |
| [Local development](platform/docs/local-development.md) | Infrastructure, migrations, identity, API usage, and testing |
| [Phase 2 architecture](platform/docs/phase-2-architecture.md) | Domain relationships, transactions, RBAC, and tenant isolation |
| [Phase 3 identity](platform/docs/phase-3-identity-architecture.md) | Keycloak clients, PKCE, JWT validation, rotation, and logout |
| [Phase 4A model registry](platform/docs/phase-4a-model-registry.md) | Registry design, scientific semantics, and language compatibility |
| [Model artifact inventory](platform/docs/model-artifact-inventory.md) | Audited model locations, provenance, availability, and unknowns |
| [Inference contracts](platform/docs/inference-contract.md) | Commit/function interfaces and future worker boundaries |
| [Checkpoint recovery](platform/docs/phase-4b1-checkpoint-recovery.md) | Safe archive inspection, staging, checksums, and readiness gates |
| [Inference runtime proposal](platform/docs/inference-runtime-setup.md) | Isolated CPU-first dependencies and compatibility requirements |
| [Development replay protocol](platform/docs/development-replay-protocol.md) | Proposed preprocessing parity and authorized replay procedure |
| [Phase 5A frontend](platform/docs/phase-5a-frontend.md) | UI architecture, session security, routes, setup, and browser verification |

## Roadmap

1. Recover and authenticate the selected trained checkpoint on the designated inference workstation.
2. Resolve label mapping and runtime provenance, then verify exact preprocessing and development replay.
3. Introduce a separately approved local inference provider with measured coverage and explicit explanation limits.
4. Verify tenant-authorized worker execution, cancellation, retries, idempotency, and transactional evidence persistence.
5. Extend frontend administration, accessibility coverage, and large-workspace workflows.
6. Evaluate CI/CD integration and operational behavior before considering wider deployment.

Final held-out evaluation remains a separate research milestone after the experimental configuration and evaluation protocol are locked.
