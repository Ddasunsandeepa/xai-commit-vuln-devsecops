"""Request-side queue admission. Worker operations use a separate database identity."""
from hashlib import sha256
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import func, select, text, update
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.intelligence.commit_binding import canonical_bytes
from app.models.domain import ScanExecution, ScanJob
from app.schemas.api import ScanCreate
from app.services.tenants import scoped_get


def simulation_request(db: Session, org: UUID, requester: UUID, body: ScanCreate):
    """Serialize identical keys before creating a job, binding or audit event."""
    if not get_settings().fixture_simulation_enabled:
        raise HTTPException(403, "Fixture simulation admission is disabled")
    key_hash = sha256(body.execution.idempotency_key.encode("ascii")).hexdigest()
    payload = body.model_dump(mode="json", exclude={"execution": {"idempotency_key"}})
    payload["commit_sha"] = body.commit_sha.lower()
    digest = sha256(canonical_bytes(payload)).hexdigest()
    scope = f"fixture-v1:{org}:{requester}:{key_hash}"
    db.execute(text("SELECT pg_catalog.pg_advisory_xact_lock(pg_catalog.hashtextextended(:scope, 0))"),
               {"scope": scope})
    existing = db.scalar(select(ScanExecution).where(
        ScanExecution.organization_id == org,
        ScanExecution.requester_id == requester,
        ScanExecution.key_sha256 == key_hash,
    ))
    if existing is not None:
        if existing.request_sha256 != digest:
            raise HTTPException(409, "Idempotency key conflicts with an earlier request")
        return scoped_get(db, ScanJob, org, existing.scan_job_id, refresh=True), None
    return None, ScanExecution(requester_id=requester, kind=body.execution.kind,
                               key_sha256=key_hash, request_sha256=digest)


def cancel_pending(db: Session, org: UUID, job_id: UUID):
    # A concurrent claim and cancellation contend on the same job row.
    cancelled = db.scalar(update(ScanJob).where(
        ScanJob.organization_id == org, ScanJob.id == job_id, ScanJob.status == "pending",
    ).values(status="cancelled", completed_at=func.clock_timestamp()).returning(ScanJob.id))
    job = scoped_get(db, ScanJob, org, job_id, refresh=True)
    if cancelled is None:
        raise HTTPException(409, "Only pending jobs can be cancelled")
    return job
