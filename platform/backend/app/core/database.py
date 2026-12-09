from functools import lru_cache
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session
from fastapi import HTTPException
from app.core.config import get_settings

@lru_cache
def get_engine():
    return create_engine(get_settings().database_url.get_secret_value(), pool_pre_ping=True, hide_parameters=True, connect_args={"connect_timeout": 3})

def get_db():
    with Session(get_engine()) as session:
        with session.begin():
            flags = session.execute(text("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname=current_user")).one()
            owns_tables = session.scalar(text("SELECT count(*) FROM pg_tables WHERE schemaname='public' AND tableowner=current_user"))
            if any(flags) or owns_tables:
                raise HTTPException(503, "Restricted runtime database role required")
            yield session

def set_context(db, principal, organization_id=None):
    for key, value in (("app.issuer", principal.issuer), ("app.subject", principal.subject), ("app.tenant_id", str(organization_id) if organization_id else "")):
        db.execute(text("SELECT set_config(:key, :value, true)"), {"key": key, "value": value})
