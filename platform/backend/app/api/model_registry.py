"""Authenticated global catalog, with explicit public DTOs and no artifact I/O."""
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import Field
from app.core.auth import get_principal
from app.intelligence.contracts import Frozen, EvidenceType, PredictionTarget
from app.intelligence.registry import get_registry, Registry
from app.intelligence.commit_binding import PINS, catalog_candidate
from typing import Literal

class PublicModel(Frozen):
    binding_candidate: str | None = None
    binding_version: str | None = None
    model_id: str
    model_version: str
    architecture: str | None
    training_dataset: str
    prediction_target: PredictionTarget
    evidence_type: EvidenceType
    training_languages: tuple[str,...]
    compatible_languages: tuple[str,...]
    validated_languages: tuple[str,...]
    language_evidence: str
    input_mode: str
    preprocessing_version: str | None
    tokenizer_class: str | None
    tokenizer_advertised_max_length: int | None
    max_token_length: int | None
    raw_patch_byte_limit: int | None
    message_token_budget: int | None
    decision_threshold: float | None
    threshold_origin: Literal["recorded_research_selection", "unknown"]
    availability: str
    artifact_integrity: str
    configuration_compatibility: str
    inference_readiness: Literal["disabled"]
    calibration_status: str
    known_limitations: tuple[str,...]

class PublicRegistry(Frozen):
    schema_version: str
    registry_version: str
    total: int = Field(ge=0)
    models: tuple[PublicModel,...]

def public_model(model, registry_version):
    candidate = catalog_candidate(model, registry_version)
    # Allowlist construction avoids leaking paths, hashes or private provenance fields.
    names=("model_id","model_version","architecture","training_dataset","prediction_target","evidence_type","training_languages","compatible_languages","validated_languages","language_evidence","input_mode","preprocessing_version","max_token_length","raw_patch_byte_limit","message_token_budget","decision_threshold","availability","artifact_integrity","configuration_compatibility","inference_readiness","calibration_status","known_limitations")
    return PublicModel(**{name:getattr(model,name) for name in names},
                       binding_candidate=candidate, binding_version=PINS[candidate].version if candidate else None,
                       tokenizer_class=model.tokenizer.tokenizer_class,
                       tokenizer_advertised_max_length=model.tokenizer.advertised_max_length,
                       threshold_origin="recorded_research_selection" if model.threshold_provenance else "unknown")

router=APIRouter(prefix="/models",tags=["model-registry"],dependencies=[Depends(get_principal)])

@router.get("",response_model=PublicRegistry)
def list_models(limit:int=Query(50,ge=1,le=100),offset:int=Query(0,ge=0),registry:Registry=Depends(get_registry)):
    return PublicRegistry(schema_version=registry.schema_version,registry_version=registry.registry_version,total=len(registry.models),models=tuple(public_model(m, registry.registry_version) for m in registry.models[offset:offset+limit]))

@router.get("/{model_id}/versions/{model_version}",response_model=PublicModel)
def get_model(model_id:str,model_version:str,registry:Registry=Depends(get_registry)):
    model=registry.find(model_id,model_version)
    if model is None:raise HTTPException(404,"Model version not found")
    return public_model(model, registry.registry_version)
