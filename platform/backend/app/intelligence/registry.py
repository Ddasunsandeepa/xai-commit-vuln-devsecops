"""Immutable operator-managed registry. Runtime loading never reads research artifacts."""
import hashlib
import json
from pathlib import Path, PurePosixPath
from functools import lru_cache
from typing import Literal
from pydantic import Field, model_validator, field_validator
from app.intelligence.contracts import Frozen, EvidenceType, PredictionTarget, TARGETS

class Artifact(Frozen):
    purpose: Literal["weights", "config", "tokenizer", "tokenizer_config", "estimator", "scaler", "vectorizer"]
    path: str
    expected_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    hash_provenance: str | None = None
    @field_validator("path")
    @classmethod
    def safe_path(cls,value):
        if not value or PurePosixPath(value).is_absolute() or "\\" in value or ":" in value or "\x00" in value or any(p in {"", ".", ".."} for p in value.split("/")):
            raise ValueError("Artifact paths must be normalized local relative paths")
        return value
    @model_validator(mode="after")
    def hash_source(self):
        if self.expected_sha256 is not None and not self.hash_provenance:
            raise ValueError("Expected hashes require provenance")
        return self

class TokenizerConfiguration(Frozen):
    tokenizer_class: str | None = None
    advertised_max_length: int | None = Field(default=None, ge=1)
    special_token_policy: str | None = None
    artifact_location: str | None = None
    @field_validator("artifact_location")
    @classmethod
    def safe_location(cls,value):
        return Artifact.safe_path(value) if value is not None else None

class ModelRecord(Frozen):
    model_id: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]{0,99}$")
    model_version: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9.-]{0,79}$")
    architecture: str | None
    training_dataset: Literal["CodeJIT", "Big-Vul"]
    prediction_target: PredictionTarget
    evidence_type: EvidenceType
    training_languages: tuple[str, ...] = ()
    compatible_languages: tuple[str, ...] = ()
    validated_languages: tuple[str, ...] = ()
    language_evidence: str
    input_mode: Literal["message", "code", "combined", "function", "structural_features"]
    preprocessing_version: str | None = None
    tokenizer: TokenizerConfiguration = TokenizerConfiguration()
    max_token_length: int | None = Field(default=None, ge=1, le=512)
    raw_patch_byte_limit: int | None = Field(default=None, ge=1)
    message_token_budget: int | None = Field(default=None, ge=1)
    decision_threshold: float | None = Field(default=None, ge=0, le=1)
    threshold_provenance: str | None = None
    artifacts: tuple[Artifact, ...] = ()
    availability: Literal["missing_weights", "present_unverified", "unknown"]
    artifact_integrity: Literal["unverified", "partial", "mismatch"] = "unverified"
    configuration_compatibility: Literal["unverified", "partial", "incompatible"] = "unverified"
    inference_readiness: Literal["disabled"] = "disabled"
    known_limitations: tuple[str, ...]
    calibration_status: Literal["uncalibrated", "unknown"]
    provenance_commit: str
    development_evidence: tuple[str, ...] = ()
    @model_validator(mode="after")
    def semantic_checks(self):
        expected = (EvidenceType.COMMIT, PredictionTarget.COMMIT) if self.training_dataset=="CodeJIT" else (EvidenceType.FUNCTION, PredictionTarget.FUNCTION)
        if (self.evidence_type,self.prediction_target) != expected:
            raise ValueError("Dataset/evidence/target mismatch")
        if self.training_dataset=="CodeJIT" and self.input_mode not in {"message","code","combined"} or self.training_dataset=="Big-Vul" and self.input_mode not in {"function","structural_features"}:
            raise ValueError("Input mode is incompatible with the prediction target")
        if self.decision_threshold is not None and not self.threshold_provenance:
            raise ValueError("Threshold provenance is required")
        if not set(self.validated_languages).issubset(self.compatible_languages):
            raise ValueError("Validated languages must be compatible")
        if self.message_token_budget is not None and self.max_token_length is not None and self.message_token_budget >= self.max_token_length-4:
            raise ValueError("Message budget exceeds tokenizer capacity")
        return self

class Registry(Frozen):
    schema_version: Literal["1"] = "1"
    registry_version: str
    audited_commit: str
    models: tuple[ModelRecord, ...]
    @model_validator(mode="after")
    def unique_versions(self):
        keys=[(m.model_id,m.model_version) for m in self.models]
        if len(keys)!=len(set(keys)):
            raise ValueError("Duplicate model identifier/version")
        return self
    def find(self, model_id, version):
        return next((m for m in self.models if (m.model_id,m.model_version)==(model_id,version)),None)

class ArtifactPolicy:
    """Explicit operator audit only. No directories are enumerated or models deserialized."""
    def __init__(self, root: Path, allowed_paths: tuple[str, ...]):
        self.root=root.resolve()
        self.allowed=frozenset(allowed_paths)
    def resolve(self, artifact: Artifact):
        if artifact.path not in self.allowed:
            raise ValueError("Artifact is not explicitly approved")
        lexical=self.root.joinpath(*PurePosixPath(artifact.path).parts)
        target=lexical.resolve()
        if target != lexical or not target.is_relative_to(self.root):
            raise ValueError("Artifact escapes approved root")
        return target
    def inspect(self, artifact: Artifact):
        target=self.resolve(artifact)
        if not target.is_file():return "missing"
        if artifact.expected_sha256 is None:return "present_unverified"
        hasher=hashlib.sha256()
        with target.open("rb") as stream:
            for block in iter(lambda:stream.read(1048576),b""):hasher.update(block)
        return "verified" if hasher.hexdigest()==artifact.expected_sha256 else "mismatch"

@lru_cache
def get_registry():
    # Fixed application configuration, never a client-provided file path.
    path=Path(__file__).with_name("registry.v1.json")
    registry=Registry.model_validate_json(path.read_text(encoding="utf-8"))
    approved=frozenset(json.loads(path.with_name("approved-artifacts.v1.json").read_text(encoding="utf-8")))
    if any(a.path not in approved for m in registry.models for a in m.artifacts):
        raise ValueError("Registry contains an artifact outside the approved inventory")
    return registry


def get_scientific_registry():
    """Operator catalog. Public registry dependency performs no scientific artifact I/O."""
    from app.intelligence.scientific_registry import load_scientific_registry
    return load_scientific_registry()
