"""Versioned inference boundaries. No model loading, prediction or network calls."""
from enum import StrEnum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator, field_validator
from pathlib import PurePosixPath

class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

class EvidenceType(StrEnum):
    COMMIT = "commit_model"
    FUNCTION = "function_model"
    STATIC = "static_analysis"
    MANUAL = "manual"

class PredictionTarget(StrEnum):
    COMMIT = "historically_inferred_vulnerability_contributing_commit"
    FUNCTION = "function_vulnerability_label"
    STATIC = "static_analysis_observation"
    MANUAL = "manual_review_observation"

TARGETS = {EvidenceType.COMMIT: PredictionTarget.COMMIT, EvidenceType.FUNCTION: PredictionTarget.FUNCTION, EvidenceType.STATIC: PredictionTarget.STATIC, EvidenceType.MANUAL: PredictionTarget.MANUAL}

class InputLimits(Frozen):
    # Transport safety limits, NOT changes to any research tokenizer/preprocessing.
    max_message_bytes: int = Field(default=65536, ge=1, le=65536)
    max_diff_bytes: int = Field(default=2097152, ge=1, le=2097152)
    max_source_bytes: int = Field(default=1048576, ge=1, le=1048576)
    max_files: int = Field(default=1024, ge=1, le=1024)
    max_total_bytes: int = Field(default=4194304, ge=1, le=4194304)

class AnalysisConfiguration(Frozen):
    model_id: str = Field(min_length=1, max_length=100, pattern=r"^[a-z0-9][a-z0-9.-]*$")
    model_version: str = Field(min_length=1, max_length=80, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9.-]*$")
    preferred_language: str | None = Field(default=None, min_length=1, max_length=40)
    limits: InputLimits = InputLimits()

class ChangedFile(Frozen):
    path: str = Field(min_length=1, max_length=512)
    change_type: Literal["added", "modified", "deleted", "renamed", "unknown"] = "unknown"
    language: str | None = Field(default=None, min_length=1, max_length=40)
    is_binary: bool = False
    @field_validator("path")
    @classmethod
    def relative_path(cls, value):
        if PurePosixPath(value).is_absolute() or any(x in value.split("/") for x in ("..", ".", "")) or "\\" in value or ":" in value or "\x00" in value:
            raise ValueError("A normalized repository-relative path is required")
        return value

class CommitInput(Frozen):
    contract_version: Literal["1"] = "1"
    kind: Literal["commit"] = "commit"
    commit_id: str = Field(pattern=r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
    message: str = Field(default="", max_length=65536)
    unified_diff: str = Field(default="", max_length=2097152)
    changed_files: tuple[ChangedFile, ...] = Field(default=(), max_length=1024)
    detected_languages: tuple[str, ...] = Field(default=(), max_length=32)
    analysis: AnalysisConfiguration
    @model_validator(mode="after")
    def enforce_limits(self):
        limits = self.analysis.limits
        message_bytes = len(self.message.encode("utf-8"))
        diff_bytes = len(self.unified_diff.encode("utf-8"))
        metadata_bytes = sum(len(f.model_dump_json().encode("utf-8")) for f in self.changed_files)
        if any(not lang.strip() or len(lang) > 40 for lang in self.detected_languages):
            raise ValueError("Invalid detected language")
        if message_bytes > limits.max_message_bytes or diff_bytes > limits.max_diff_bytes or len(self.changed_files) > limits.max_files or message_bytes + diff_bytes + metadata_bytes > limits.max_total_bytes:
            raise ValueError("Commit input exceeds declared byte/file limits")
        return self

class FunctionInput(Frozen):
    contract_version: Literal["1"] = "1"
    kind: Literal["function"] = "function"
    source: str = Field(min_length=1, max_length=1048576)
    language: str | None = Field(default=None, min_length=1, max_length=40)
    function_name: str | None = Field(default=None, max_length=200)
    file: ChangedFile | None = None
    commit_id: str | None = Field(default=None, pattern=r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
    source_state: Literal["before", "after", "unknown"] = "unknown"
    analysis: AnalysisConfiguration
    @model_validator(mode="after")
    def enforce_limits(self):
        size = len(self.source.encode("utf-8"))
        metadata_size = len(self.file.model_dump_json().encode("utf-8")) if self.file else 0
        metadata_size += len((self.function_name or "").encode("utf-8")) + len((self.language or "").encode("utf-8"))
        if size > self.analysis.limits.max_source_bytes or size + metadata_size > self.analysis.limits.max_total_bytes:
            raise ValueError("Function source exceeds declared byte limits")
        return self

class InputCoverage(Frozen):
    total_changed_lines: int | None = Field(default=None, ge=0)
    visible_changed_lines: int | None = Field(default=None, ge=0)
    fraction: float | None = Field(default=None, ge=0, le=1)
    measurement_method: str | None = Field(default=None, max_length=200)
    raw_patch_truncated: bool | None = None
    token_truncated: bool | None = None
    @model_validator(mode="after")
    def consistent(self):
        if self.fraction is not None and (self.total_changed_lines is None or self.visible_changed_lines is None or not self.measurement_method):
            raise ValueError("Coverage fractions need measured counts and a method")
        if self.total_changed_lines is not None and self.visible_changed_lines is not None:
            if self.visible_changed_lines > self.total_changed_lines:
                raise ValueError("Visible lines exceed total")
            expected = self.visible_changed_lines/self.total_changed_lines if self.total_changed_lines else None
            if self.fraction is not None and (expected is None or abs(self.fraction-expected)>1e-9):
                raise ValueError("Inconsistent coverage fraction")
        return self

class VisibleEvidence(Frozen):
    source: Literal["message", "diff", "function", "none"] = "none"
    visible_tokens: int | None = Field(default=None, ge=0)
    visible_lines: int | None = Field(default=None, ge=0)
    # Counts/scope only; raw code, messages and arbitrary metadata are excluded.

class InferenceOutput(Frozen):
    contract_version: Literal["1"] = "1"
    model_id: str
    model_version: str
    evidence_type: EvidenceType
    prediction_target: PredictionTarget
    model_score: float | None = Field(default=None, ge=0, le=1)
    decision_threshold: float | None = Field(default=None, ge=0, le=1)
    decision_label: Literal["positive_label", "negative_label"] | None = None
    calibration_status: Literal["uncalibrated", "unknown", "calibrated"] = "unknown"
    coverage: InputCoverage = InputCoverage()
    visible_evidence: VisibleEvidence = VisibleEvidence()
    explanation_scope: Literal["none", "visible_input_only", "partial", "unknown"] = "none"
    known_limitations: tuple[str, ...] = ()
    inference_duration_ms: float | None = Field(default=None, ge=0)
    execution_status: Literal["unavailable", "unsupported", "insufficient_evidence", "failed", "completed"]
    reason_code: str
    @model_validator(mode="after")
    def evidence_and_status(self):
        if TARGETS[self.evidence_type] != self.prediction_target:
            raise ValueError("Evidence type and prediction target differ")
        if self.execution_status != "completed":
            if any(v is not None for v in (self.model_score,self.decision_label,self.decision_threshold,self.inference_duration_ms)) or self.coverage != InputCoverage() or self.visible_evidence != VisibleEvidence() or self.explanation_scope != "none":
                raise ValueError("Unexecuted output cannot contain predictions or measured coverage")
        elif self.evidence_type in (EvidenceType.COMMIT,EvidenceType.FUNCTION):
            if self.model_score is None or self.decision_threshold is None or self.decision_label is None or self.inference_duration_ms is None:
                raise ValueError("Completed model execution requires score, threshold, label and duration")
            expected="positive_label" if self.model_score>=self.decision_threshold else "negative_label"
            if self.decision_label!=expected:
                raise ValueError("Decision label disagrees with threshold")
        return self
