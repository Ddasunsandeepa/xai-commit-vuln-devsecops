from datetime import datetime
from uuid import UUID
from typing import Literal
from urllib.parse import urlsplit
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Role = Literal["owner", "admin", "analyst", "developer", "viewer"]
class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
class OrganizationCreate(Input):
    name: str = Field(min_length=1, max_length=200)
    slug: str = Field(min_length=2, max_length=80, pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
class MembershipCreate(Input):
    user_id: UUID
    role: Literal["admin", "analyst", "developer", "viewer"]
class RepositoryCreate(Input):
    name: str = Field(min_length=1, max_length=200)
    provider: Literal["github", "gitlab", "bitbucket", "other"]
    external_id: str = Field(min_length=1, max_length=255)
    url: str = Field(max_length=1000)
    default_branch: str = Field(default="main", min_length=1, max_length=255)
    preferred_language: str | None = Field(default=None, max_length=40)
    @field_validator("url")
    @classmethod
    def safe_url(cls, value):
        url = urlsplit(value)
        if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("Use a credential-free HTTPS repository URL without query or fragment")
        return value
class ModelSelection(Input):
    candidate: str = Field(min_length=1, max_length=100, pattern=r"^[a-z0-9_]+$")
    version: str = Field(min_length=1, max_length=80)
    mode: Literal["code", "message", "combined"]

class SimulationRequest(Input):
    kind: Literal["fixture_simulation"]
    idempotency_key: str = Field(min_length=16, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")


class ScanCreate(Input):
    repository_id: UUID
    commit_sha: str = Field(pattern=r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
    trigger_type: Literal["manual", "ci", "webhook"] = "manual"
    model: ModelSelection | None = None
    execution: SimulationRequest | None = None

    @model_validator(mode="after")
    def validate_execution(self):
        if self.execution is not None and (self.model is None or self.trigger_type != "manual"):
            raise ValueError("Fixture simulation requires a manually bound scan")
        return self


class SimulationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    kind: Literal["fixture_simulation"]
    attempt: int
    max_attempts: int
    available_at: datetime
    failure_reason: str | None

class ScanBindingOut(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    candidate: str
    version: str
    mode: Literal["code", "message", "combined"]
    input_sha256: str
    parent_sha: str
    detected_languages: tuple[str, ...]
    compatibility: Literal["compatible", "insufficient_evidence"]
    reason: str
    development_profile: str
    development_compatibility: Literal["verified"] = "verified"
    deployment: Literal["unavailable"] = "unavailable"
    inference_readiness: Literal["disabled"] = "disabled"
    state: Literal["awaiting_eligible_executor", "cancelled"] = "awaiting_eligible_executor"

class Output(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    created_at: datetime
class OrganizationOut(Output):
    name: str
    slug: str
    status: str
    updated_at: datetime
class MembershipOut(Output):
    organization_id: UUID
    user_id: UUID
    role: Role
class RepositoryOut(Output):
    organization_id: UUID
    name: str
    provider: str
    external_id: str
    url: str
    default_branch: str
    preferred_language: str | None
    status: str
    updated_at: datetime
class ScanOut(Output):
    binding: ScanBindingOut | None = None
    execution: SimulationOut | None = None
    organization_id: UUID
    repository_id: UUID
    commit_sha: str
    trigger_type: str
    status: str
    started_at: datetime | None
    completed_at: datetime | None
class UserOut(Output):
    email: str
    display_name: str
    active: bool
