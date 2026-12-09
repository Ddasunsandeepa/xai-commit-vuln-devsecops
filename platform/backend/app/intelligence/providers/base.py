from typing import Protocol, runtime_checkable
from app.intelligence.contracts import CommitInput, FunctionInput, InferenceOutput, EvidenceType
from app.intelligence.registry import ModelRecord

@runtime_checkable
class CommitProvider(Protocol):
    def analyze(self, request: CommitInput) -> InferenceOutput: ...

@runtime_checkable
class FunctionProvider(Protocol):
    def analyze(self, request: FunctionInput) -> InferenceOutput: ...

class UnavailableProvider:
    """Only production provider in Phase 4A: it never loads or executes a model."""
    def __init__(self, model: ModelRecord):
        self.model=model
    def analyze(self, request: CommitInput | FunctionInput) -> InferenceOutput:
        if (request.analysis.model_id,request.analysis.model_version)!=(self.model.model_id,self.model.model_version):
            raise ValueError("Requested model pin differs from provider")
        expected=CommitInput if self.model.evidence_type==EvidenceType.COMMIT else FunctionInput
        if not isinstance(request,expected):
            raise TypeError("Commit and function inference inputs are separate contracts")
        return InferenceOutput(model_id=self.model.model_id,model_version=self.model.model_version,evidence_type=self.model.evidence_type,prediction_target=self.model.prediction_target,calibration_status=self.model.calibration_status,known_limitations=self.model.known_limitations,execution_status="unavailable",reason_code="inference_disabled")
