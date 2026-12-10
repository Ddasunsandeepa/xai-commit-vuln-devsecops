# Phase 5A: enterprise frontend foundation

## Product and visual design

The console uses a restrained dark-first interface with charcoal/forest surfaces, olive action accents, system typography, compact data tables and minimal motion. Navigation separates implemented workspace capabilities from non-interactive Planned intelligence entries. Responsive tables scroll within their panels; mobile navigation is an off-canvas sidebar with Escape/Tab handling, focus restoration and an inert underlying workspace. A session-only light theme is available. Dialogs use Radix focus management through owned shadcn-style components. Skeletons, empty/error states, status labels, confirmation dialogs, pagination and form validation are implemented.

No fabricated scores, vulnerabilities, findings, explanations or security trends are shown. Overview counts come from real API responses; 20+ means a paginated count lower bound, not a fabricated total. The model registry total comes from its API envelope. Repository filtering is explicitly current-page filtering. Tables follow backend UUID ordering and do not claim globally newest-first ordering.

## Stack and architecture

Next.js App Router, TypeScript, React, Tailwind CSS v4, manually owned shadcn-style Button/Dialog primitives using Radix/CVA, Lucide, TanStack Query, React Hook Form and Zod. Exact versions and integrity/resolution metadata are committed in package.json/package-lock.json. No ML packages are installed.

```mermaid
flowchart LR
    Browser[Browser / no bearer-token storage] --> Next[Next.js protected routes]
    Next --> OIDC[Keycloak / Code + PKCE S256]
    Next --> Redis[(Server sessions / Redis DB 1)]
    Browser --> BFF[Same-origin allowlisted API BFF]
    BFF --> API[Existing FastAPI / verified bearer access token]
    API --> DB[(Existing PostgreSQL RLS and memberships)]
```

The browser holds only an opaque random session ID in an HttpOnly, SameSite=Lax cookie. Redis stores access/refresh tokens and a minimal display profile with a fixed maximum eight-hour lifetime. Redis keys hash the random ID. Authorization transaction state, nonce and verifier are AES-GCM encrypted in a separate five-minute HttpOnly cookie. Tokens are not in localStorage, sessionStorage, frontend JSON responses or public environment variables. The public OIDC client has no client secret.

openid-client validates authorization response state, PKCE, nonce and signed ID-token claims via non-repudiation checks. Trusted discovery endpoints must share the configured issuer origin. FastAPI independently validates the access token and tenant membership. Refresh happens server-side when a token is near expiry, using a bounded Redis lease to avoid duplicate refreshes. Invalid refresh clears the server session. Session expiry clears browser query caches and returns to sign-in.

Logout is a same-origin fetch with strict Origin verification. It removes the Redis session and cookie, clears client cache and initiates Keycloak's end-session flow without putting an ID token in the URL. Keycloak may require confirmation to end its SSO session; local logout is already complete. If Redis is unavailable during logout, cookie clearing still happens, but an existing server entry can remain until TTL expiry. Production needs Redis TLS/authentication and operational controls; do not treat the local unauthenticated Redis instance as a production secret store.

## Implemented routes

| UI route | Behavior |
|---|---|
| /login | Real Keycloak sign-in, safe expiry/service/callback errors |
| /overview | Real loaded counts, registered scan requests, explicit research boundaries |
| /organizations | List/create/select organizations |
| /members | Owner/admin membership list and creation by existing account UUID |
| /repositories | Paginated inventory, registration, current-page filter |
| /repositories/[id] | Real metadata, authorized archival and scan-request entry |
| /scans | Paginated requests and creation; execution-disabled notice |
| /scans/[id] | Lifecycle metadata, pending cancellation, no-analysis state |
| /models | Authenticated registry, separate commit/function evidence filters |
| /models/[id]/[version] | Actual architecture/target/language/readiness/limitations and recorded threshold |
| /settings | Account UUID, identity, selected membership role and platform boundaries |

Findings, Explainability, AI investigation and CI/CD integrations are non-interactive Planned navigation entries. No simulated pages, worker execution, repository fetching or model inference were added.

## Actual API integration

The BFF only forwards GET/POST to allowlisted existing /me, /organizations, organization membership/repository/scan collections and details/actions, /models and model versions, and system status endpoints. It does not accept arbitrary target URLs or forward browser Authorization/cookie headers upstream. Server-side bearer tokens are attached internally. POST bodies are streamed with a 64 KiB ceiling; pagination keys are restricted. Responses are no-store and 401/403/404/409/422/503 are handled with safe user-facing messages.

One minimal backend addition was necessary: **GET /api/v1/me/memberships**. The original API did not expose the caller's role to viewers/developers without attempting an owner/admin membership-list endpoint. The new endpoint returns only the authenticated user's existing membership rows, with pagination, current_user validation, explicit user filtering and existing RLS. No database or policy changes. Two real PostgreSQL regression tests verify unauthenticated rejection and cross-user isolation.

Typed response interfaces in src/lib/api-types.ts were generated from the actual FastAPI OpenAPI schemas. They are a snapshot, not automatic API synchronization. Reinspect/regenerate types when the backend schema changes. The new self-membership response reuses the existing MembershipOut schema.

Role controls are presentation only: owners/admins manage repositories/members, owners appoint admins, analysts/developers can request scans, and viewers remain read-only. Backend authorization remains authoritative. Membership removal/role edits/owner transfer and global identity lookup do not exist and are not invented by the UI. Scan registration offers the first 100 active/inactive repository records from the backend page and filters to active choices; larger organizations need a paginated repository picker in a later iteration. Organization/own-membership selectors traverse pages with a 10,000-record safety ceiling and fail rather than guessing roles beyond it.

Tenant query keys include organization IDs. Switching organizations cancels and removes tenant queries before changing selection; global catalog and own-access metadata can remain. Logout/401 clears the entire query client. No tenant selection/token is persisted in browser storage.

## Local setup

Existing services: PostgreSQL 55432, Redis 56379 and Keycloak 8180. Port 3000 was already occupied and was left untouched. This console binds only **127.0.0.1:3100**. The existing API process on port 8001 was not interrupted; use a separate updated backend on 8002.

From repository root, reconcile the managed public client (preserves realm/users):

```powershell
platform/backend/.venv/Scripts/python.exe platform/backend/scripts/identity_client.py
```

Exact development-only additions: redirect `http://127.0.0.1:3100/api/auth/callback`, web origin `http://127.0.0.1:3100`, and post-logout redirect `http://127.0.0.1:3100/login`. Existing Swagger/helper redirects are preserved. No wildcards, password grant, implicit flow or client secrets were added. Changes are in the committed realm JSON and were applied successfully to the running local Keycloak client.

Terminal 1:

```powershell
cd platform/backend
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8002
```

Terminal 2:

```powershell
cd platform/frontend
npm ci
# Copy .env.example to .env.local only if not already prepared.
# Set a cryptographically random SESSION_SECRET of at least 32 characters.
npm run dev
```

An ignored .env.local was generated for this workspace without printing secrets. Do not overwrite existing local credentials. Open `http://127.0.0.1:3100`. API_BASE_URL points to localhost:8002/api/v1; OIDC uses the exact existing loopback issuer; REDIS_URL uses logical DB 1 to separate frontend session keys. There are no NEXT_PUBLIC secret variables and no frontend-to-FastAPI CORS relaxation is needed.

For a local production-build check:

```powershell
npm run build
npm run start
```

DEPLOYMENT_ENV is explicit and independent of Next's NODE_ENV: development permits opted-in literal loopback HTTP even when testing a production build. DEPLOYMENT_ENV=production rejects that exception and requires HTTPS origins and rediss infrastructure. Configure an exact production origin, TLS identity provider, credentials-protected Redis and new exact Keycloak redirects before deployment. The local .env.example is not a production deployment preset.

## Browser security and accessibility

Nonce-based CSP scripts, same-origin connect policy, no-referrer, frame denial, nosniff, camera/microphone/geolocation restrictions, secure HTTPS cookies and strict same-origin POST verification are implemented. Inline styles are allowed for UI primitives; development alone permits unsafe-eval for Next tooling. No external fonts, analytics, AI calls or script CDNs. The backend JWT/RLS controls are unchanged. Production CSP/nonces require dynamic server rendering; this is not a static export.

All forms have labels, invalid-state feedback, bounded fields, Zod checks, safe backend errors and pending states. Radix dialogs trap/restore focus. Navigation has current-page markers and a skip link; icon buttons are labeled. Reduced-motion CSS disables transitions. The optional light theme is not persisted and must be selected again after reload.

## Verification

```powershell
cd platform/frontend
npm run lint
npm run typecheck
npm test
npm run build
npm audit --omit=dev
```

Lint/type checking/production build passed. Final unit suite: **22 passed**. Production npm audit: **0 vulnerabilities reported** at verification time. The installed ESLint 9 dependency emits an npm support/deprecation notice; it currently passes with the pinned Next config. Audit results are a point-in-time dependency check, not a security certification.

Backend regression command from repository root:

```powershell
platform/backend/.venv/Scripts/python.exe -m pytest platform/backend/tests -q --tb=short
```

**99 passed, 1 pre-existing Starlette/httpx deprecation warning**. All previous 97 backend tests remain passing.

Browser QA uses installed Chrome through Playwright (no browser download). With both servers running:

```powershell
cd platform/frontend
npm run test:browser
```

The browser config contains this workstation's explicit Chrome executable path; adjust it to an approved installed browser on another workstation. Trace, video, storage-state recording and automatic failure screenshots are disabled. Synthetic identity credentials are read locally without output; helper failures redact credential details. Do not enable --showlocals, HTTP debug/HAR/trace capture or token logging.

Verified: real interactive Keycloak login, protected navigation, organization creation/switching, repository registration, pending scan creation/cancellation, actual registry/model details, desktop/mobile layout and navigation, HttpOnly/SameSite cookie and no localStorage tokens, local logout and renewed protected-navigation rejection. Screenshots are under ignored test-results/visual and contain only synthetic QA records and real public catalog metadata. No vulnerability predictions were produced. Repository archival/member UI actions are wired to real APIs and covered by backend tests, but were not separately exercised in the initial browser workflow. Remote SSO logout confirmation is not asserted as completed by the browser test.

## Remaining work

Production deployment review, Redis operational hardening, optional richer large-organization selectors, direct browser coverage for member creation/archival, cross-browser/manual screen-reader review, full locale/time-zone preferences, persisted theme settings and automatic API-type regeneration remain future work. Model integration stays in Phase 4B.2 on the separate workstation; no ML dependency is present here.

## Exact frontend file inventory

- `platform/frontend/.env.example`
- `platform/frontend/.gitignore`
- `platform/frontend/README.md`
- `platform/frontend/components.json`
- `platform/frontend/eslint.config.mjs`
- `platform/frontend/next-env.d.ts`
- `platform/frontend/next.config.ts`
- `platform/frontend/package-lock.json`
- `platform/frontend/package.json`
- `platform/frontend/playwright.config.ts`
- `platform/frontend/postcss.config.mjs`
- `platform/frontend/src/app/(console)/layout.tsx`
- `platform/frontend/src/app/(console)/members/page.tsx`
- `platform/frontend/src/app/(console)/models/[id]/[version]/page.tsx`
- `platform/frontend/src/app/(console)/models/page.tsx`
- `platform/frontend/src/app/(console)/organizations/page.tsx`
- `platform/frontend/src/app/(console)/overview/page.tsx`
- `platform/frontend/src/app/(console)/repositories/[id]/page.tsx`
- `platform/frontend/src/app/(console)/repositories/page.tsx`
- `platform/frontend/src/app/(console)/scans/[id]/page.tsx`
- `platform/frontend/src/app/(console)/scans/page.tsx`
- `platform/frontend/src/app/(console)/settings/page.tsx`
- `platform/frontend/src/app/api/auth/callback/route.ts`
- `platform/frontend/src/app/api/auth/login/route.ts`
- `platform/frontend/src/app/api/auth/logout/route.ts`
- `platform/frontend/src/app/api/backend/[...path]/route.ts`
- `platform/frontend/src/app/api/session/route.ts`
- `platform/frontend/src/app/error.tsx`
- `platform/frontend/src/app/globals.css`
- `platform/frontend/src/app/layout.tsx`
- `platform/frontend/src/app/login/page.tsx`
- `platform/frontend/src/app/not-found.tsx`
- `platform/frontend/src/app/page.tsx`
- `platform/frontend/src/components/action-form.tsx`
- `platform/frontend/src/components/common.tsx`
- `platform/frontend/src/components/providers.tsx`
- `platform/frontend/src/components/shell.tsx`
- `platform/frontend/src/components/ui/button.tsx`
- `platform/frontend/src/components/ui/dialog.tsx`
- `platform/frontend/src/components/workspace-pages.tsx`
- `platform/frontend/src/lib/api-types.ts`
- `platform/frontend/src/lib/api.ts`
- `platform/frontend/src/lib/server/auth.ts`
- `platform/frontend/src/lib/server/config.ts`
- `platform/frontend/src/lib/server/proxy-policy.ts`
- `platform/frontend/src/lib/utils.ts`
- `platform/frontend/src/proxy.ts`
- `platform/frontend/tests/browser/workflow.spec.ts`
- `platform/frontend/tests/foundation.test.tsx`
- `platform/frontend/tests/server-only.ts`
- `platform/frontend/tests/setup.ts`
- `platform/frontend/tsconfig.json`
- `platform/frontend/vitest.config.mts`

Additional modified files: platform/backend/app/api/tenants.py; platform/infrastructure/docker/keycloak/vulnintel-realm.json; platform/docs/local-development.md; platform/docs/implementation-status.md. New backend test: platform/backend/tests/test_frontend_memberships.py. All authored changes stay under platform/. No source research files or sealed artifacts were inspected or modified. No commit/push or hosting publication was performed.
