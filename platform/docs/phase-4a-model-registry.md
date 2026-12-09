# Phase 4A: research model registry

## Scope and architecture

Phase 4A adds an immutable configuration-based model catalog, inference contracts and a deterministic language compatibility resolver. It does not select a production model, load weights, execute scans, persist findings, add database migrations, or start workers. The existing PostgreSQL schema, RLS, Keycloak identity and memberships are unchanged.

```mermaid
flowchart LR
    Operator[Reviewed operator metadata] --> Manifest[Versioned registry JSON]
    Manifest --> Typed[Immutable validated registry]
    Token[Keycloak access token] --> Catalog[Read-only catalog API]
    Typed --> Catalog
    Request[Separate commit/function contracts] --> Resolver[Language compatibility resolver]
    Typed --> Resolver
    Request --> Disabled[Unavailable provider]
    Typed --> Disabled
    Disabled --> Output[Unavailable output with null score]
    Worker[Future tenant-scoped worker] -. future .-> Provider[Verified local inference adapter]
```

## Registry and artifact inventory

- `platform/backend/app/intelligence/registry.v1.json`: schema version 1; registry version `research-inventory-1`; immutable research snapshot at commit recorded in `audited_commit`.
- `approved-artifacts.v1.json`: exact operator-approved paths for optional artifact checks. No recursive search is performed.
- `registry.py`: frozen Pydantic records, duplicate `(model_id, model_version)` rejection, target/evidence consistency, threshold/hash provenance and path validation.
- `model-artifact-inventory.md`: sanitized internal inventory with exact repository-relative evidence and artifact locations.

There are 16 records: six CodeJIT transformer/input configurations, two Big-Vul transformer candidates and eight Big-Vul serialized baseline groups. The 15 unique pickle files are not all independent complete models; some are vectorizers/scalers and legacy models share a vectorizer. All eight transformer candidates lack weights. All serialized baselines are present but unverified. No record is inference-ready.

The registry deliberately separates:

1. Availability: missing weights, serialized resources present/unverified, or unknown.
2. Artifact integrity: partial local metadata fingerprinting or unverified, never an implied trained-weight check.
3. Configuration compatibility: partial/unverified; file presence alone is not replay compatibility.
4. Inference readiness: disabled for every record.

Availability is an audit snapshot, not a live filesystem probe. Recovering a file does not automatically make a record ready. Changes require a reviewed model/registry version and artifact verification. Local hashes fingerprint bytes at audit time, not independent provenance evidence; historical E10 weight checksums cannot be verified while weights are missing. CRLF conversion can affect raw metadata fingerprints. No checkpoint is assumed available because its report is tracked.

Model versions pin this research snapshot, not a new trained model. Recorded thresholds are retained with their development report provenance; none is changed, retuned or activated. Unknown legacy/v3 properties stay null. A tokenizer's advertised maximum (512) is distinct from the recorded research input limit (256). Explicit preprocessing descriptions are metadata, not a claim that a compatible inference adapter exists.

## Scientific semantics and language routing

CodeJIT target: historically inferred vulnerability-contributing commit labels. Big-Vul target: function vulnerability labels. Static and manual observations have separate contract categories. No function/commit score fusion or probability averaging exists. Uncalibrated model scores must not be displayed as confirmed vulnerability probabilities.

`routing/compatibility.py` normalizes common aliases and deterministically inspects all detected languages. A preferred language never overrides unsupported detected languages. Mixed inputs need compatibility for every detected language. Missing detection, unknown compatibility, unvalidated language evidence or preference conflicts produce `insufficient_evidence`; known mismatches produce `unsupported`. Positive compatibility does not imply inference availability.

All real records have empty individually validated language lists. Big-Vul preprocessing's C/C++ filter supports candidate compatibility but not a per-language deployment validation claim. CodeJIT project-level descriptions do not establish changed-file language compatibility, so these records remain unknown. PHP, JavaScript, Python and C# are not silently routed into a model. Synthetic test fixtures alone exercise a positive validated-language branch.

## Authenticated read-only API

- `GET /api/v1/models?limit=50&offset=0`
- `GET /api/v1/models/{model_id}/versions/{model_version}`

Both require an existing verified bearer access token. This is a global operator-managed catalog, not a tenant-owned resource; it returns no organization data and needs no organization identifier. It uses authentication directly, without creating memberships or granting tenant roles. The endpoint does not read or deserialize model artifacts.

Responses use an explicit public DTO: identifier/version, architecture/dataset/target/evidence, language evidence, input/preprocessing limits, tokenizer class/advertised limit, recorded threshold and a safe threshold-origin category, availability/integrity/compatibility/readiness, calibration and limitations. Paths, local roots, raw configuration, expected checksums and internal report/provenance fields are omitted. There are no upload, mutation or inference endpoints.

Capabilities now reports registry/contracts implemented, language routing as compatibility-resolver-only, and inference unavailable. Existing pending scan jobs remain pending unless explicitly cancelled.

## Security and operations

Artifacts are trusted operator resources, not uploads. `ArtifactPolicy` rejects non-allowlisted paths, traversal, absolute paths, URLs, drive paths and symlink redirection both outside and within the approved root. Optional checks read only an exact named artifact and may compute SHA256; they do not parse model contents. Public requests never invoke these checks. There is no automatic download, remote code loading or private-code transmission. No pickle/joblib deserialization exists in this layer. Future transformer loading must prefer safetensors, use local-only resources and disable remote code execution.

Commit and function inputs have explicit byte/file limits; input values are not logged. See `inference-contract.md` for limits and worker boundaries. Current request schemas are internal contracts, not public code-upload endpoints; a future inference HTTP route also needs a transport/body-size limit before JSON parsing.

## Verification commands

From the repository root, with existing PostgreSQL/Redis/Keycloak services running:

```powershell
platform/backend/.venv/Scripts/python.exe -m pytest platform/backend/tests/test_model_registry.py -q --tb=short
platform/backend/.venv/Scripts/python.exe -m pytest platform/backend/tests -q --tb=short
platform/backend/.venv/Scripts/python.exe -m compileall -q platform/backend/app platform/backend/tests
```

Start a new backend process to load the new router:

```powershell
cd platform/backend
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8002
```

Open Swagger, authenticate via the existing PKCE flow and inspect `/api/v1/models`. The unchanged original port-8001 process needs an owner-managed restart to serve new code. Tests use only synthetic registry/artifact fixtures; full-suite identity cases continue to use real Keycloak and synthetic application data, never sealed research data.

## Phase 4B recommendation

Recover one authorized CodeJIT candidate and its tokenizer with verified provenance/checksum, then reproduce exact message/patch construction and numerical replay on approved development fixtures. Keep the selected threshold unchanged. Implement a pinned local safetensors provider with measured byte/token/changed-line coverage, explicit calibration/explanation limits and resource/time bounds. Validate language scope before routing; keep Big-Vul as a separate function provider. Only after provider and worker isolation tests pass should a versioned worker role, dispatch/claim protocol and transactional finding persistence be enabled. Do not use the sealed allocation for application integration.
