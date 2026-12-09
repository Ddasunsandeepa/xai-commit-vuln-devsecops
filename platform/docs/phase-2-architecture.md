# Phase 2 architecture

VulnIntel AI uses a modular FastAPI monolith. This application foundation is separate from `src/`, research `data/`, `models/`, and `reports/`. No research data is needed for platform tests.

```mermaid
flowchart LR
    Client -->|Bearer access token| API[FastAPI routers]
    API --> Auth[Trusted OIDC JWKS validation]
    Auth --> Service[Tenant services and role dependencies]
    Service --> DB[(PostgreSQL 16 with RLS)]
    API --> Redis[(Redis 7 connectivity)]
    Migrator[Separate migration identity] --> DB
    Service -. future .-> Worker[Scan execution interface]
    Worker -. future .-> Models[Versioned inference providers]
```

## Module boundaries

- `app/core`: configuration, identity validation, transaction/session management, Redis connection.
- `app/models/domain.py`: seven SQLAlchemy entities.
- `app/schemas/api.py`: explicit request/response contracts.
- `app/services/tenants.py`: scoped resource lookup and fixed-field audit events.
- `app/api`: system and tenant routers.
- `alembic/versions/0001_foundation.py`: frozen PostgreSQL DDL, grants, RLS and bootstrap functions. No production `create_all()`.
- Existing `intelligence/`, `workers/`, and `agents/` remain future extension boundaries.

## Relationships

```mermaid
erDiagram
    ORGANIZATION ||--o{ MEMBERSHIP : has
    USER ||--o{ MEMBERSHIP : joins
    ORGANIZATION ||--o{ REPOSITORY : owns
    REPOSITORY ||--o{ SCAN_JOB : receives
    SCAN_JOB ||--o{ FINDING : records
    ORGANIZATION ||--o{ AUDIT_EVENT : records
    USER ||--o{ AUDIT_EVENT : acts
```

All entities use UUID primary keys and timezone-aware timestamps. Membership uniqueness is `(organization_id, user_id)`; identities are unique by `(issuer, subject)`, not mutable email. Repository provider identities are unique within their organization. Scan/repository and finding/scan relationships use composite organization/resource foreign keys.

## Tenant isolation

A request opens one SQLAlchemy transaction. JWT identity determines `app.issuer` and `app.subject`; `set_config(..., true)` sets transaction-local identity and tenant values. Membership is verified before organization context is selected. Session close rolls back failures. Commit and rollback both clear local values before pool reuse.

`vulnintel_runtime` is a non-owner, non-superuser, non-BYPASSRLS login with no migration-role membership. Database request dependencies and readiness reject privileged/table-owner connections. RLS is enabled on all seven domain tables. Runtime users see their own identity and memberships; organizations are visible only to members; tenant resource access additionally requires the selected organization and a current active membership. SQL policies also enforce write roles. Runtime findings writes are denied by absence of an insert policy. Audit records have no runtime update/delete grant.

The migration owner intentionally bypasses RLS. Narrow SECURITY DEFINER helpers resolve the current actor/membership and bootstrap an organization with its owner atomically. Functions use fixed search paths and qualified tables, and PUBLIC execution is revoked. Ordinary runtime clients cannot insert organizations or owner memberships. There is no generic admin SQL endpoint.

This is defense against application query mistakes, not a security boundary against theft of the shared runtime database password: trusted API code sets the JWT-derived context. Migration credentials must never be available to the API in deployment. PostgreSQL RLS owner behavior: https://www.postgresql.org/docs/16/ddl-rowsecurity.html

## Authentication and authorization

Configure issuer, API audience and a trusted HTTPS JWKS URL together. JWT validation requires asymmetric signatures, issuer, audience, expiration, issued-at and subject. Algorithms are explicitly allowlisted; no unsigned tokens or development bypass. Missing OIDC configuration means protected requests cannot authenticate. Test overrides exist only in test code.

Owner: appoint administrators and other non-owner members, manage repositories and jobs. Admin: manage repositories/jobs and add analyst/developer/viewer members. Analyst/developer: read resources, create/cancel pending jobs. Viewer: read resources. Membership listing is owner/admin only. Owner transfer, member removal, invitations, role editing and account administration are deliberately not implemented.

Every authenticated identity can create an organization; deployment will need organization creation quotas/rate limits. New members must first authenticate via `/me`, then provide their UUID to the owner through an approved channel. The API does not offer a global identity directory. No identity-provider management integration is implemented.

JWT validation reference: https://pyjwt.readthedocs.io/en/stable/usage.html

## Scan lifecycle and future integration

Lifecycle vocabulary: pending -> running -> completed/failed; pending -> cancelled. Only pending creation and cancellation are exposed in this phase. No worker consumes jobs, and the API cannot mark a job running/completed or return predictions. Future workers need separate privileges, idempotency, retry rules, timestamp transitions and job dispatch after transaction commit.

Findings distinguish `commit_model`, `function_model`, `static_analysis` and `manual` evidence. A future uncalibrated score is model output, not a confirmed vulnerability probability. Model adapters must expose model/version, input coverage and explanation scope. Big-Vul function and CodeJIT commit evidence must remain separate. This phase neither loads checkpoints nor changes thresholds.

## Security assumptions and limitations

Compose is local development only: services bind to localhost; Redis is unauthenticated inside the isolated Docker network. Use authenticated TLS Redis, verified PostgreSQL TLS, managed secrets and a least-privilege migration owner for deployment. Production settings require OIDC, `rediss://` and PostgreSQL `sslmode=verify-full`; operators must supply valid certificates and credentials. Container image major tags are not immutable production supply-chain pins.

Repository URLs reject embedded credentials, queries and fragments. No repository fetching occurs. Scan errors and explanation metadata currently have no client write endpoint. Audit metadata is server-generated and empty; future producers must use a strict allowlist and never log raw patches, tokens or exception strings. Error responses omit submitted values and database details.

External OIDC end-to-end validation, rate limits, abuse controls, backup/restore, centralized logging, worker orchestration, Kubernetes and production load/security review remain future work. Liveness is independent of dependencies; readiness checks PostgreSQL privileges/migration revision and Redis. Resources are retained rather than deleted to preserve research auditability.
