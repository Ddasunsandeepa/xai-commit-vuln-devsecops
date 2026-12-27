import uuid
from datetime import datetime
from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, ForeignKey, ForeignKeyConstraint, Index, String, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    pass

class Identity:
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class Updated:
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

class Organization(Identity, Updated, Base):
    __tablename__ = "organizations"
    name: Mapped[str] = mapped_column(String(200))
    slug: Mapped[str] = mapped_column(String(80), unique=True)
    status: Mapped[str] = mapped_column(String(20), default="active")
    __table_args__ = (CheckConstraint("status IN ('active','suspended')"),)

class User(Identity, Updated, Base):
    __tablename__ = "users"
    email: Mapped[str] = mapped_column(String(320))
    display_name: Mapped[str] = mapped_column(String(200))
    issuer: Mapped[str] = mapped_column(String(500))
    subject: Mapped[str] = mapped_column(String(255))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    __table_args__ = (UniqueConstraint("issuer", "subject"),)

class OrganizationMembership(Identity, Base):
    __tablename__ = "organization_memberships"
    organization_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organizations.id"), index=True)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"), index=True)
    role: Mapped[str] = mapped_column(String(20))
    __table_args__ = (UniqueConstraint("organization_id", "user_id"), CheckConstraint("role IN ('owner','admin','analyst','developer','viewer')"))

class Repository(Identity, Updated, Base):
    __tablename__ = "repositories"
    organization_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organizations.id"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    provider: Mapped[str] = mapped_column(String(30))
    external_id: Mapped[str] = mapped_column(String(255))
    url: Mapped[str] = mapped_column(String(1000))
    default_branch: Mapped[str] = mapped_column(String(255), default="main")
    preferred_language: Mapped[str | None] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(20), default="active")
    __table_args__ = (UniqueConstraint("organization_id", "id"), UniqueConstraint("organization_id", "provider", "external_id"), CheckConstraint("status IN ('active','archived')"))

class ScanJob(Identity, Base):
    __tablename__ = "scan_jobs"
    binding_record: Mapped["ScanBinding | None"] = relationship(lazy="selectin")

    @property
    def binding(self):
        if self.binding_record is None:
            return None
        summary = self.binding_record.provenance["summary"]
        return {**summary, "state": "cancelled"} if self.status == "cancelled" else summary

    organization_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organizations.id"), index=True)
    repository_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True))
    commit_sha: Mapped[str] = mapped_column(String(64))
    trigger_type: Mapped[str] = mapped_column(String(20), default="manual")
    status: Mapped[str] = mapped_column(String(20), default="pending")
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_details: Mapped[dict | None] = mapped_column(JSONB)
    __table_args__ = (UniqueConstraint("organization_id", "id"), ForeignKeyConstraint(["organization_id", "repository_id"], ["repositories.organization_id", "repositories.id"]), CheckConstraint("status IN ('pending','running','completed','failed','cancelled')"), CheckConstraint("trigger_type IN ('manual','ci','webhook')"), CheckConstraint("(status IN ('pending','cancelled') OR started_at IS NOT NULL) AND (status NOT IN ('completed','failed','cancelled') OR completed_at IS NOT NULL)"), Index("ix_scan_jobs_org_status", "organization_id", "status"))

class ScanBinding(Base):
    __tablename__ = "scan_bindings"
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    scan_job_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    requester_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"))
    provenance: Mapped[dict] = mapped_column(JSONB)
    __table_args__ = (
        ForeignKeyConstraint(["organization_id", "scan_job_id"], ["scan_jobs.organization_id", "scan_jobs.id"]),
        CheckConstraint("octet_length(provenance::text) <= 16384"),
    )

class Finding(Identity, Base):
    __tablename__ = "findings"
    organization_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organizations.id"), index=True)
    scan_job_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True))
    evidence_type: Mapped[str] = mapped_column(String(30))
    model_identifier: Mapped[str | None] = mapped_column(String(200))
    model_version: Mapped[str | None] = mapped_column(String(100))
    prediction_score: Mapped[float | None] = mapped_column(Float)
    severity: Mapped[str | None] = mapped_column(String(20))
    explanation_metadata: Mapped[dict] = mapped_column(JSONB, default=dict)
    __table_args__ = (ForeignKeyConstraint(["organization_id", "scan_job_id"], ["scan_jobs.organization_id", "scan_jobs.id"]), CheckConstraint("evidence_type IN ('function_model','commit_model','static_analysis','manual')"), CheckConstraint("prediction_score IS NULL OR (prediction_score >= 0 AND prediction_score <= 1)"))

class AuditEvent(Identity, Base):
    __tablename__ = "audit_events"
    organization_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("organizations.id"), index=True)
    actor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"))
    action: Mapped[str] = mapped_column(String(80))
    resource_type: Mapped[str] = mapped_column(String(80))
    resource_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True))
    sanitized_metadata: Mapped[dict] = mapped_column(JSONB, default=dict)
