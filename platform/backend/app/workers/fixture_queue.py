"""One transaction per operation. The caller provides a dedicated worker engine."""
from datetime import datetime
from typing import Literal
from uuid import UUID

from sqlalchemy import Engine, text

from app.workers.contracts import FixtureClaim

Failure = Literal["timeout", "worker_error"]


class FixtureQueue:
    def __init__(self, engine: Engine):
        self.engine = engine

    def claim(self, organization_id: UUID, seconds: int = 120) -> FixtureClaim | None:
        with self.engine.begin() as connection:
            row = connection.execute(
                text("SELECT * FROM public.app_claim_fixture(:org, :seconds)"),
                {"org": organization_id, "seconds": seconds},
            ).mappings().one_or_none()
            return FixtureClaim.model_validate(row) if row is not None else None

    def _transition(self, claim: FixtureClaim, action: str, seconds: int = 0,
                    reason: Failure | None = None) -> datetime | None:
        with self.engine.begin() as connection:
            return connection.scalar(
                text("SELECT public.app_transition_fixture(:org, :job, :lease, :action, :seconds, :reason)"),
                {"org": claim.organization_id, "job": claim.job_id, "lease": claim.lease_id,
                 "action": action, "seconds": seconds, "reason": reason},
            )

    def renew(self, claim: FixtureClaim, seconds: int = 120) -> FixtureClaim | None:
        expiry = self._transition(claim, "renew", seconds)
        return claim.model_copy(update={"lease_expires_at": expiry}) if expiry else None

    def retry(self, claim: FixtureClaim, reason: Failure, delay_seconds: int) -> bool:
        return self._transition(claim, "retry", delay_seconds, reason) is not None

    def complete(self, claim: FixtureClaim) -> bool:
        return self._transition(claim, "complete") is not None

    def fail(self, claim: FixtureClaim, reason: Failure) -> bool:
        return self._transition(claim, "fail", reason=reason) is not None

    def expire_exhausted(self, claim: FixtureClaim) -> bool:
        return self._transition(claim, "expire") is not None

    def recover_exhausted(self, organization_id: UUID) -> bool:
        """Close at most one abandoned final attempt without a caller-held lease."""
        return self._recover(organization_id, False)

    def retire_ineligible(self, organization_id: UUID) -> bool:
        """Dispose of one pending or expired job whose source is no longer eligible."""
        return self._recover(organization_id, True)

    def _recover(self, organization_id: UUID, ineligible: bool) -> bool:
        with self.engine.begin() as connection:
            return connection.scalar(
                text("SELECT public.app_recover_fixture(:org, :ineligible)"),
                {"org": organization_id, "ineligible": ineligible},
            )
