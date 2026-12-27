from fastapi import HTTPException
from sqlalchemy import select
from app.models.domain import AuditEvent

def record_event(db, org, actor, action, resource):
    # Fixed, server-generated fields only; no client metadata or exception text.
    db.add(AuditEvent(organization_id=org, actor_id=actor.id, action=action, resource_type=resource.__tablename__, resource_id=resource.id, sanitized_metadata={}))

def scoped_get(db, model, org, identifier, *, lock=False):
    query = select(model).where(model.organization_id == org, model.id == identifier)
    item = db.scalar(query.with_for_update() if lock else query)
    if item is None:
        raise HTTPException(404, "Resource not found")
    return item
