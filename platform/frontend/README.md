# VulnIntel AI console

Next.js frontend and same-origin BFF for the existing FastAPI platform. Tokens remain in Redis, never browser storage. Model inference and worker execution are disabled.

See [frontend architecture and setup](../docs/phase-5a-frontend.md).

```powershell
npm ci
# Prepare .env.local from .env.example; use a fresh random SESSION_SECRET.
npm run dev
```

Open http://127.0.0.1:3100. Backend must run at localhost:8002 using the current source. PostgreSQL, Redis and Keycloak must be running. Apply the exact registered local client configuration with the existing operator script before first sign-in.

```powershell
npm run lint
npm run typecheck
npm test
npm run build
```
