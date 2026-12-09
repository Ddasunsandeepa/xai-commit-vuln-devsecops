"""Synthetic fixtures only: never opens research weights, data or experiment reports."""
import json
from datetime import datetime, timezone, timedelta
from uuid import uuid4
import pytest
from pydantic import ValidationError
from fastapi.testclient import TestClient
from app.intelligence.registry import Artifact, ArtifactPolicy, ModelRecord, Registry, get_registry
from app.intelligence.contracts import AnalysisConfiguration, InputLimits, ChangedFile, CommitInput, FunctionInput, InferenceOutput, InputCoverage, EvidenceType, PredictionTarget
from app.intelligence.routing.compatibility import resolve_compatibility
from app.intelligence.providers.base import UnavailableProvider
from app.core.auth import get_principal, Principal
from app.main import app

@pytest.fixture
def model():
    return ModelRecord(model_id="synthetic-commit",model_version="1",architecture="synthetic-not-a-trained-model",training_dataset="CodeJIT",prediction_target=PredictionTarget.COMMIT,evidence_type=EvidenceType.COMMIT,compatible_languages=("C","C++"),validated_languages=("C",),language_evidence="Synthetic test fixture only",input_mode="code",decision_threshold=0.5,threshold_provenance="synthetic fixture",availability="missing_weights",known_limitations=("Synthetic test fixture only; no real prediction",),calibration_status="uncalibrated",provenance_commit="synthetic",artifacts=(Artifact(purpose="weights",path="private/approved/model.safetensors"),),development_evidence=("private/development-report.json",))

def registry_for(model):
    return Registry(registry_version="synthetic-1",audited_commit="synthetic",models=(model,))

def commit_request(model,**changes):
    values=dict(commit_id="a"*40,unified_diff="synthetic",analysis=AnalysisConfiguration(model_id=model.model_id,model_version=model.model_version))
    return CommitInput(**(values|changes))

def test_registry_is_frozen_and_schema_valid(model):
    registry=registry_for(model)
    assert registry.find(model.model_id,model.model_version)==model
    with pytest.raises(ValidationError):registry.registry_version="changed"
    with pytest.raises(ValidationError):model.known_limitations=()
    with pytest.raises(ValidationError):ModelRecord.model_validate(model.model_dump()|{"extra":"unapproved"})

def test_duplicate_versions_rejected(model):
    with pytest.raises(ValidationError):Registry(registry_version="x",audited_commit="synthetic",models=(model,model))
    other=ModelRecord.model_validate(model.model_dump()|{"model_version":"2"})
    assert len(Registry(registry_version="x",audited_commit="synthetic",models=(model,other)).models)==2

@pytest.mark.parametrize("path",["../weights","/tmp/weights","C:/weights","models/../secret","models//weights","models/./weights","https://example.invalid/weights","models\\weights",""])
def test_invalid_artifact_paths(path):
    with pytest.raises(ValidationError):Artifact(purpose="weights",path=path)

def test_missing_and_unverified_artifacts(tmp_path):
    artifact=Artifact(purpose="weights",path="approved/weights.safetensors")
    policy=ArtifactPolicy(tmp_path,(artifact.path,))
    assert policy.inspect(artifact)=="missing"
    (tmp_path/"approved").mkdir();(tmp_path/artifact.path).write_bytes(b"synthetic-not-a-model")
    assert policy.inspect(artifact)=="present_unverified"

def test_artifact_hash_and_allowlist(tmp_path):
    import hashlib
    p=tmp_path/"weight";p.write_bytes(b"synthetic")
    artifact=Artifact(purpose="weights",path="weight",expected_sha256=hashlib.sha256(b"synthetic").hexdigest(),hash_provenance="synthetic fixture")
    assert ArtifactPolicy(tmp_path,("weight",)).inspect(artifact)=="verified"
    p.write_bytes(b"changed")
    assert ArtifactPolicy(tmp_path,("weight",)).inspect(artifact)=="mismatch"
    with pytest.raises(ValueError):ArtifactPolicy(tmp_path,()).inspect(artifact)

@pytest.mark.parametrize("destination",["outside","internal-unapproved"])
def test_resolved_artifact_escape_rejected(tmp_path,monkeypatch,destination):
    from pathlib import Path
    root=tmp_path/"root";root.mkdir()
    artifact=Artifact(purpose="weights",path="link/weights")
    policy=ArtifactPolicy(root,(artifact.path,))
    redirected=tmp_path/"outside" if destination=="outside" else root/"unapproved"
    original=Path.resolve
    def resolve(path,*args,**kwargs):
        return redirected if path==root/"link/weights" else original(path,*args,**kwargs)
    monkeypatch.setattr(Path,"resolve",resolve)
    with pytest.raises(ValueError):policy.resolve(artifact)

@pytest.mark.parametrize("language",["PHP","Python","JavaScript","C#"])
def test_unsupported_language_not_overridden_by_preference(model,language):
    result=resolve_compatibility(model,(language,),"C")
    assert result.status=="unsupported" and not result.experimentally_validated

def test_unknown_and_unvalidated_compatibility(model):
    assert resolve_compatibility(model,(),"C").model_compatibility=="unknown"
    unknown=ModelRecord.model_validate(model.model_dump()|{"compatible_languages":(),"validated_languages":()})
    assert resolve_compatibility(unknown,("C",)).status=="insufficient_evidence"
    assert resolve_compatibility(model,("cpp",)).status=="insufficient_evidence"
    assert resolve_compatibility(model,("c",)).status=="compatible"
    assert resolve_compatibility(model,("C",),"C++").reason_code=="language_preference_conflict"
    assert resolve_compatibility(model,("C","Python")).status=="unsupported"

def test_dataset_and_evidence_separation(model):
    with pytest.raises(ValidationError):ModelRecord.model_validate(model.model_dump()|{"evidence_type":"function_model"})
    with pytest.raises(ValidationError):InferenceOutput(model_id="synthetic",model_version="1",evidence_type="function_model",prediction_target=PredictionTarget.COMMIT,execution_status="unavailable",reason_code="synthetic")

def test_provider_unavailable_and_wrong_contract(model):
    provider=UnavailableProvider(model)
    result=provider.analyze(commit_request(model))
    assert result.execution_status=="unavailable"
    assert result.model_score is None and result.decision_threshold is None and result.decision_label is None
    assert result.coverage.fraction is None and result.coverage.token_truncated is None
    with pytest.raises(TypeError):provider.analyze(FunctionInput(source="synthetic",analysis=AnalysisConfiguration(model_id=model.model_id,model_version=model.model_version)))
    with pytest.raises(ValueError):provider.analyze(commit_request(model,analysis=AnalysisConfiguration(model_id=model.model_id,model_version="different")))

def test_function_provider_is_separate(model):
    function=ModelRecord.model_validate(model.model_dump()|{"model_id":"synthetic-function","training_dataset":"Big-Vul","prediction_target":PredictionTarget.FUNCTION,"evidence_type":EvidenceType.FUNCTION,"input_mode":"function"})
    request=FunctionInput(source="synthetic",analysis=AnalysisConfiguration(model_id=function.model_id,model_version=function.model_version))
    assert UnavailableProvider(function).analyze(request).evidence_type==EvidenceType.FUNCTION
    with pytest.raises(TypeError):UnavailableProvider(function).analyze(commit_request(function))

def test_nonexecuted_cannot_fake_scores_or_coverage(model):
    base=dict(model_id=model.model_id,model_version=model.model_version,evidence_type=model.evidence_type,prediction_target=model.prediction_target,execution_status="unavailable",reason_code="synthetic")
    for fields in ({"model_score":0.9},{"decision_threshold":0.5},{"inference_duration_ms":10},{"coverage":InputCoverage(raw_patch_truncated=False)}):
        with pytest.raises(ValidationError):InferenceOutput(**(base|fields))

def test_completed_output_requires_consistent_decision(model):
    base=dict(model_id=model.model_id,model_version=model.model_version,evidence_type=model.evidence_type,prediction_target=model.prediction_target,execution_status="completed",reason_code="synthetic_test_only")
    with pytest.raises(ValidationError):InferenceOutput(**base)
    with pytest.raises(ValidationError):InferenceOutput(**base,model_score=0.2,decision_threshold=0.5,decision_label="positive_label",inference_duration_ms=1)

def test_byte_limits_and_files(model):
    analysis=AnalysisConfiguration(model_id=model.model_id,model_version=model.model_version,limits=InputLimits(max_message_bytes=3))
    with pytest.raises(ValidationError):commit_request(model,message="\u00e9\u00e9",analysis=analysis)
    with pytest.raises(ValidationError):InputLimits(max_diff_bytes=2097153)
    with pytest.raises(ValidationError):ChangedFile(path="../private")
    with pytest.raises(ValidationError):commit_request(model,changed_files=(ChangedFile(path="a.c"),ChangedFile(path="b.c")),analysis=AnalysisConfiguration(model_id=model.model_id,model_version=model.model_version,limits=InputLimits(max_files=1)))
    with pytest.raises(ValidationError):FunctionInput(source="\u00e9\u00e9",analysis=AnalysisConfiguration(model_id=model.model_id,model_version=model.model_version,limits=InputLimits(max_source_bytes=3)))

def test_coverage_is_measured_not_invented():
    with pytest.raises(ValidationError):InputCoverage(fraction=0.5)
    with pytest.raises(ValidationError):InputCoverage(total_changed_lines=1,visible_changed_lines=2)
    with pytest.raises(ValidationError):InputCoverage(total_changed_lines=4,visible_changed_lines=1,fraction=0.5,measurement_method="synthetic")

@pytest.fixture
def registry_client(model):
    app.dependency_overrides[get_registry]=lambda:registry_for(model)
    with TestClient(app) as client:yield client
    app.dependency_overrides.clear()

def test_registry_requires_authentication(registry_client):
    assert registry_client.get("/api/v1/models").status_code==401

def test_authenticated_registry_metadata_and_no_paths(registry_client):
    app.dependency_overrides[get_principal]=lambda:Principal("https://synthetic.invalid","reader","reader@example.invalid","reader")
    response=registry_client.get("/api/v1/models")
    assert response.status_code==200
    data=response.json();assert data["total"]==1
    assert data["models"][0]["inference_readiness"]=="disabled"
    text=response.text
    for forbidden in ("artifacts","artifact_location","expected_sha256","provenance_commit","development_evidence","threshold_provenance"):
        assert forbidden not in text
    assert "private/" not in text
    assert registry_client.get("/api/v1/models/synthetic-commit/versions/1").status_code==200
    assert registry_client.get("/api/v1/models/synthetic-commit/versions/missing").status_code==404
    assert registry_client.get("/api/v1/models?limit=0").status_code==422
    assert registry_client.get("/api/v1/models?offset=1").json()["models"]==[]
    assert registry_client.post("/api/v1/models",json={}).status_code==405
