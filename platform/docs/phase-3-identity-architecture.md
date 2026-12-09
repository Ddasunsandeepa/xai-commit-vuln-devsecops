# Phase 3: Keycloak identity integration

## Implementation and trust boundaries

Keycloak 26.8.2 is pinned as `quay.io/keycloak/keycloak:26.8.2`. It is the latest patch release identified from the official release information during implementation, including security fixes after 26.8.0: https://www.keycloak.org/2026/11/keycloak-2682-released . This pin makes local behavior reproducible; review future security updates explicitly rather than relying on an unversioned image.

```mermaid
sequenceDiagram
    participant Browser as Browser / development PKCE helper
    participant KC as Keycloak vulnintel realm
    participant API as FastAPI
    participant DB as PostgreSQL application database
    Browser->>KC: Authorization request, state, S256 challenge
    KC->>Browser: Login form
    Browser->>KC: User authentication
    KC->>Browser: Authorization code at exact redirect URI
    Browser->>KC: Code plus original verifier
    KC->>Browser: Access token and ID token
    Browser->>API: Bearer access token (not ID token)
    API->>KC: Trusted configured JWKS (cached)
    API->>API: Signature, issuer, audience, exp, iat, sub, token type
    API->>DB: Resolve/provision issuer + subject identity
    API->>DB: Verify organization membership and transaction-local tenant context
    DB->>DB: RLS and composite constraints
    API->>Browser: Tenant-authorized response
```

Keycloak authenticates identities. It does not assign application tenant roles. PostgreSQL memberships remain authoritative for owner/admin/analyst/developer/viewer authorization. Realm roles are ignored by the API. Local identities retain stable `(issuer, subject)` keys; email and display name do not grant privileges.

## Development infrastructure

- Existing Compose project name and PostgreSQL/Redis volumes are preserved.
- Keycloak publishes only `127.0.0.1:8180`; port 8080 was already occupied.
- Keycloak database: `vulnintel_identity`, owned by a separate `vulnintel_identity` login with no superuser, role creation, database creation or BYPASSRLS privileges.
- Database provisioning is repeatable against the existing volume; it creates only missing dedicated resources and checks role privilege flags/database ownership. It does not reset databases or rotate existing database credentials.
- PUBLIC CONNECT is revoked on the identity database. The application runtime role has no access to it.
- Keycloak stores state in PostgreSQL, not ephemeral container storage. It depends on PostgreSQL health and has a management-port readiness check. Management port 9000 is not published.

Startup realm import uses `IGNORE_EXISTING`; it never resets an existing realm. `scripts/identity_client.py` reconciles only the two managed application clients and their required default scopes, then creates missing synthetic users. It is repeatable and does not delete identities. Changes to other existing realm settings require deliberate admin review; editing the import JSON alone does not update those settings in an existing realm.

## Realm and clients

Committed realm: `platform/infrastructure/docker/keycloak/vulnintel-realm.json`.

Realm `vulnintel` disables self-registration, reset-password flow (no SMTP configured), and remember-me; enables brute-force protection. Access tokens last 300 seconds; SSO idle timeout is 1800 seconds and maximum session is 36000 seconds. No credentials or users are embedded in committed JSON.

`vulnintel-web` is public, uses Authorization Code flow with mandatory PKCE S256, and disables implicit flow, direct/password grants and service accounts. Exact redirects are:

- `http://127.0.0.1:8001/docs/oauth2-redirect`
- `http://127.0.0.1:8002/docs/oauth2-redirect`
- `http://127.0.0.1:8765/callback` (synthetic scripted flow; no callback server is needed because the helper intercepts the redirect)

Web origins match those three local origins; no wildcards. `basic`, `profile`, `email`, `acr`, and `web-origins` are default client scopes. The `basic` scope is necessary to retain the subject claim in access tokens on this Keycloak release.

`vulnintel-api` is a bearer-only resource audience. An audience mapper adds `vulnintel-api` to access tokens and deliberately does not add it to ID tokens. API validation additionally requires access-token claim `typ=Bearer`.

## Exact issuer and TLS

Local issuer is exactly `http://127.0.0.1:8180/realms/vulnintel`; trusted JWKS is the same origin plus `/protocol/openid-connect/certs`; expected audience is `vulnintel-api`. Do not substitute `localhost` in browser URLs: it changes the origin/issuer contract.

This phase uses an explicit loopback HTTP development exception because no trusted local certificate infrastructure was configured. `VULNINTEL_OIDC_ALLOW_LOOPBACK_HTTP=true` is accepted only for development/test, with literal hosts localhost, 127.0.0.1 or ::1. Arbitrary private IPs, DNS suffix tricks, 0.0.0.0, mixed origins, userinfo and query/fragment URLs are rejected. The exception is forbidden in production. TLS verification is never globally disabled.

Keycloak regards loopback as a secure context and sets Secure login cookies. Browsers such as Chromium support this loopback behavior, while httpx does not send those cookies over HTTP. The fixed-origin development helper explicitly replays only realm-path cookies to its validated 127.0.0.1:8180 login action. This behavior is confined to the development script, not the API or production authentication. Safari or stricter browser policies may require trusted local TLS.

Production must use a stable canonical HTTPS issuer, trusted certificates, Keycloak production startup mode, a reverse proxy configured for trusted forwarding, managed secrets and a dedicated least-privilege database setup. A future containerized backend cannot use 127.0.0.1 to reach this host provider; deploy a canonical HTTPS identity hostname resolvable by browser and containers rather than changing issuer to an internal Docker service name. Local TLS instructions: https://www.keycloak.org/server/enabletls .

## Token validation and rotation

The API trusts only configured JWKS, never token-supplied jku/x5u URLs. Allowed asymmetric algorithms remain explicit. Validation checks signature, exact issuer, API audience, expiration, issued-at and nonempty bounded subject, plus access-token type. ID tokens, unsigned tokens and unsupported algorithms are rejected. No authentication bypass was added.

JWKS uses a 300-second set cache and disables indefinite per-signing-key caching. The installed PyJWT 2.15.1 implementation refreshes an unknown key identifier after its 30-second refresh cooldown, mitigating random-kid fetch storms. Rotation tests verify cached reuse, cooldown rejection and refresh after cooldown. Operators should retain old keys during rollout; new-key acceptance can be delayed by the cooldown. Removed keys may remain trusted until the 300-second set cache expires. Retrieval failure is sanitized HTTP 503; invalid/unknown tokens are HTTP 401. Short-lived access tokens are not introspected on each request; disabling a Keycloak user or logout does not immediately invalidate an already issued access token.

## Login, user provisioning and logout

Start the API at port 8002 from the backend directory. Swagger `/docs` exposes the OAuth authorization-code scheme; Authorize uses `vulnintel-web` and PKCE automatically. Sign in with a synthetic account; passwords are only in ignored local configuration. Do not paste them into chat or commit them.

`identity_client.py` creates alice/bob with random local passwords, complete synthetic profiles, and no required first-login actions. Administration uses the built-in local master `admin-cli` workflow; this credential is never used by the API or normal browser client. `--rotate-dev-passwords` explicitly rotates only these two synthetic passwords. Normal repeat runs preserve them. Provisioning scripts are local administrative tools and must not be exposed as HTTP endpoints or shipped as a production auth service.

`GET /api/v1/me` provisions the local identity after JWT verification. Organization creation still atomically establishes its owner in PostgreSQL; adding another user's UUID creates only the requested membership. No tenant administrator rights are inferred from Keycloak claims.

Swagger Authorize/Logout clears its local authorization state but does not necessarily end the Keycloak SSO session. End SSO via the Keycloak account console at `http://127.0.0.1:8180/realms/vulnintel/account/`, or the OIDC end-session endpoint using the ID token hint and the configured exact post-logout redirect `http://127.0.0.1:8002/docs`. Do not put tokens in copied terminal commands or logs. A future frontend must implement end-session/refresh handling; it is not part of this phase.

## Verification and known limitations

Real integration tests use Keycloak-issued tokens through Authorization Code + PKCE and PostgreSQL RLS; there are no principal overrides in those tests. They create synthetic organizations, repositories and pending scans and verify cross-tenant and viewer restrictions. Ordinary authentication tests use generated signing keys; the original 15 regression cases remain (their valid synthetic JWT fixture now includes the required access-token type).

Capabilities reports `authentication=configured` when settings exist and `authentication_integration=not_probed`: this describes that request's lack of an end-to-end probe. It never turns historical test success into a fabricated runtime health assertion. Verification outcomes are recorded separately in implementation status.

Initial diagnostics exposed a synthetic password in a pytest argument traceback; both synthetic passwords were rotated. Real-token assertions now report only route/status failures and hide helper argument tracebacks. Do not enable pytest `--showlocals`, verbose HTTP debug logging, or raw exception/payload logging with real tokens.

No model execution, frontend framework, agent library or research change was introduced. Production TLS, real external users, MFA policies, backups, admin account hardening, refresh-token UI and real-browser interactive testing remain deployment work. The local master bootstrap admin is temporary; establish a durable managed administrator before production. Scripted PKCE and live API checks do not prove every browser's cookie policy.
