from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy import text
from app.core.config import get_settings
from app.core.database import get_engine
from app.core.redis import get_redis
router = APIRouter()
@router.get("/health")
def health():
    return {"status": "healthy", "service": "platform-api"}
@router.get("/capabilities")
def capabilities(settings=Depends(get_settings)):
    return {"model_registry": "implemented", "inference_contracts": "implemented", "model_inference": "unavailable", "multi_tenant": "implemented", "authentication": "configured" if settings.oidc_issuer else "unavailable", "authentication_integration": "not_probed", "scan_execution": "planned", "agentic_analysis": "planned", "explainability": "planned", "ci_cd_integration": "planned", "language_routing": "compatibility_resolver_only"}
@router.get("/ready")
def ready():
    checks = {}
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
            role = conn.execute(text("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname=current_user")).one()
            owns_tables = conn.scalar(text("SELECT count(*) FROM pg_tables WHERE schemaname='public' AND tableowner=current_user"))
            checks["database"] = not any(role) and not owns_tables and conn.scalar(text("SELECT version_num FROM alembic_version")) == "0001"
    except Exception:
        checks["database"] = False
    try:
        checks["redis"] = bool(get_redis().ping())
    except Exception:
        checks["redis"] = False
    ok = all(checks.values())
    return JSONResponse({"status": "ready" if ok else "not_ready", "checks": checks}, status_code=200 if ok else 503)
