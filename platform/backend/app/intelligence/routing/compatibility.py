from typing import Literal
from pydantic import Field
from app.intelligence.contracts import Frozen
from app.intelligence.registry import ModelRecord

ALIASES={"c":"C","c++":"C++","cpp":"C++","c#":"C#","csharp":"C#","php":"PHP","python":"Python","py":"Python","javascript":"JavaScript","js":"JavaScript","java":"Java","go":"Go","ruby":"Ruby"}

def normalize(language):
    return ALIASES.get(language.strip().lower(),language.strip())

class CompatibilityResult(Frozen):
    status: Literal["compatible", "unsupported", "insufficient_evidence"]
    detected_languages: tuple[str, ...]
    preferred_language: str | None
    model_compatibility: Literal["compatible", "incompatible", "unknown"]
    experimentally_validated: bool
    reason_code: str

def resolve_compatibility(model: ModelRecord, detected_languages: tuple[str, ...], preferred_language: str | None = None):
    detected=tuple(sorted({normalize(lang) for lang in detected_languages if lang.strip()}))
    preferred=normalize(preferred_language) if preferred_language else None
    common=dict(detected_languages=detected,preferred_language=preferred)
    if not detected:
        return CompatibilityResult(**common,status="insufficient_evidence",model_compatibility="unknown",experimentally_validated=False,reason_code="language_not_detected")
    if not model.compatible_languages:
        return CompatibilityResult(**common,status="insufficient_evidence",model_compatibility="unknown",experimentally_validated=False,reason_code="compatibility_not_established")
    if not set(detected).issubset(model.compatible_languages):
        return CompatibilityResult(**common,status="unsupported",model_compatibility="incompatible",experimentally_validated=False,reason_code="detected_language_not_supported")
    if preferred and preferred not in detected:
        return CompatibilityResult(**common,status="insufficient_evidence",model_compatibility="compatible",experimentally_validated=False,reason_code="language_preference_conflict")
    valid=set(detected).issubset(model.validated_languages)
    return CompatibilityResult(**common,status="compatible" if valid else "insufficient_evidence",model_compatibility="compatible",experimentally_validated=valid,reason_code="validated_language_match" if valid else "language_validation_missing")
