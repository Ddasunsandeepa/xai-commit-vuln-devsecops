"""Future worker boundaries only: no Celery app, claim loop or dispatch side effects."""
from typing import Protocol, Literal
from uuid import UUID
from datetime import datetime
from pydantic import Field
from app.intelligence.contracts import Frozen

class ModelPin(Frozen):
    model_id: str
    model_version: str
    registry_version: str

class JobLease(Frozen):
    organization_id: UUID
    job_id: UUID
    worker_subject: str
    lease_id: UUID
    lease_expires_at: datetime
    attempt: int = Field(ge=1, le=3)


class FixtureClaim(JobLease):
    kind: Literal["fixture_simulation"] = "fixture_simulation"


class JobClaim(JobLease):
    idempotency_key: str = Field(min_length=16,max_length=200)
    model_pins: tuple[ModelPin, ...] = Field(min_length=1,max_length=8)
    max_runtime_seconds: int = Field(default=120,ge=1,le=300)
    max_memory_mib: int = Field(default=2048,ge=128,le=8192)

class ScanExecutor(Protocol):
    def execute(self, claim: JobClaim) -> Literal["completed", "failed", "cancelled"]: ...
