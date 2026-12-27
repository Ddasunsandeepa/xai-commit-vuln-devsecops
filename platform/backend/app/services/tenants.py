from fastapi import HTTPException
from sqlalchemy import select, text
from app.models.domain import AuditEvent, Repository

def record_event(db, org, actor, action, resource):
    # Fixed, server-generated fields only; no client metadata or exception text.
    db.add(AuditEvent(organization_id=org, actor_id=actor.id, action=action, resource_type=resource.__tablename__, resource_id=resource.id, sanitized_metadata={}))

def scoped_get(db, model, org, identifier, *, refresh=False):
    query = select(model).where(model.organization_id == org, model.id == identifier)
    item = db.scalar(query.execution_options(populate_existing=refresh))
    if item is None:
        raise HTTPException(404, "Resource not found")
    return item


def lock_scan_repository(db, org, identifier):
    # The definer only locks. Read the current row through the caller's RLS policy.
    locked = db.scalar(
        text("SELECT public.app_lock_scan_repository(:org, :repo)"),
        {"org": org, "repo": identifier},
    )
    if locked is not True:
        raise HTTPException(404, "Resource not found")
    return scoped_get(db, Repository, org, identifier, refresh=True)
