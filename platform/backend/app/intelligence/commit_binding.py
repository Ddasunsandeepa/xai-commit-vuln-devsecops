"""Phase 4C.1. Immutable synthetic commit resolution and metadata-only binding."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
from typing import Literal
from uuid import UUID

from fastapi import HTTPException
from pydantic import Field, ValidationError

from app.intelligence.contracts import AnalysisConfiguration, ChangedFile, CommitInput, Frozen
from app.intelligence.registry import ModelRecord, Registry
from app.intelligence.routing.compatibility import resolve_compatibility
from app.intelligence.scientific_registry import PINNED
from app.models.domain import Repository
from app.schemas.api import ModelSelection, ScanBindingOut

CATALOG_VERSION = "research-inventory-1"
PUBLIC_VERSION = "research-v3-29d1307"
SUMMARY_SHA256 = "fe63cf7e477010e1ed90e30ba0ee44131bcbdd83d2252c50dd2fd622097614f9"
MAPPING_SHA256 = "f958fa6c8f2d378cd7eb61f9f75977489cccd5a6dec3154eaf233a609d53fb88"
FIXTURE_ID = "vulnintel-fixture-v1"
FIXTURE_URL = "https://example.invalid/vulnintel-fixture-v1"
ROOT_SHA = "0418c5306f18245d2bf0933eac74ae7e611607ca"
COMMIT_SHA = "9c1f6c2190145637bfdbd59b631385b0923e545d"


class RuntimePins(Frozen):
    config: str = Field(alias="config.json")
    checkpoint: str = Field(alias="model.safetensors")
    tokenizer: str = Field(alias="tokenizer.json")
    tokenizer_config: str = Field(alias="tokenizer_config.json")


class CandidatePin(Frozen):
    catalog_id: str
    mode: Literal["code", "message", "combined"]
    version: Literal["e12-original-v1"]
    runtime_sha256: RuntimePins
    semantic_sha256: str
    preprocessing_sha256: str
    development_profile: str


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def load_pins():
    # Metadata only. Never resolve research paths or invoke Git from a request.
    rows = json.loads(Path(__file__).with_name("commit-bindings.v1.json").read_bytes())
    if sha256(canonical_bytes(rows)).hexdigest() != MAPPING_SHA256:
        raise ValueError("Authoritative binding snapshot fingerprint mismatch")
    return MappingProxyType({name: CandidatePin.model_validate(row) for name, row in rows.items()})


PINS = load_pins()


def catalog_candidate(model: ModelRecord, registry_version: str) -> str | None:
    if (registry_version != CATALOG_VERSION or model.model_version != PUBLIC_VERSION
            or model.training_dataset != "CodeJIT"):
        return None
    return next((name for name, pin in PINS.items()
                 if pin.catalog_id == model.model_id and pin.mode == model.input_mode), None)


@dataclass(frozen=True)
class FixtureCommit:
    parents: tuple[str, ...]
    message: str
    patch: str
    files: tuple[ChangedFile, ...]


COMMITS = MappingProxyType({
    ROOT_SHA: FixtureCommit((), "Initial fixture\n", "", ()),
    COMMIT_SHA: FixtureCommit(
        (ROOT_SHA,), "Update fixture value\n",
        "diff --git a/sample.py b/sample.py\n"
        "index 0a979d4..85ff5e8 100644\n"
        "--- a/sample.py\n+++ b/sample.py\n"
        "@@ -1 +1 @@\n-value = 1\n+value = 2\n",
        (ChangedFile(path="sample.py", change_type="modified"),),
    ),
})


class CanonicalInput(Frozen):
    extraction_version: Literal["fixture-commit-v1"] = "fixture-commit-v1"
    organization_id: UUID
    repository_id: UUID
    fixture_id: Literal["vulnintel-fixture-v1"] = FIXTURE_ID
    commit_sha: str
    parent_sha: str
    mode: Literal["code", "message", "combined"]
    message: str
    patch: str
    changed_files: tuple[ChangedFile, ...]
    detected_languages: tuple[str, ...]
    detection: Literal["fixture-extension-v1"] = "fixture-extension-v1"
    message_bytes: int
    patch_bytes: int

    def digest(self):
        return sha256(canonical_bytes(self.model_dump(mode="json"))).hexdigest()


def resolve_input(repo: Repository, commit_sha: str, selection: ModelSelection) -> CanonicalInput:
    if repo.status != "active":
        raise HTTPException(409, "Repository is archived")
    if (repo.provider, repo.external_id, repo.url, repo.default_branch) != (
        "other", FIXTURE_ID, FIXTURE_URL, "main"
    ):
        raise HTTPException(404, "Repository has no authorized fixture")
    commit = COMMITS.get(commit_sha.lower())
    if commit is None:
        raise HTTPException(404, "Commit not found in authorized repository")
    if not commit.parents:
        raise HTTPException(422, "Root commits are unsupported")
    if len(commit.parents) != 1 or commit.parents[0] not in COMMITS:
        raise HTTPException(422, "Commit requires a single known parent")
    if selection.mode != "code" and not commit.message.strip():
        raise HTTPException(422, "Commit message required")
    if selection.mode != "message" and not commit.patch.strip():
        raise HTTPException(422, "Commit patch required")
    # The fixture detector covers only the single known extension. Unknown files cannot
    # establish positive language evidence for a mixed input.
    languages = ("Python",) if commit.files and all(file.path.endswith(".py") for file in commit.files) else ()
    try:
        source = CommitInput(
            commit_id=commit_sha.lower(), message=commit.message, unified_diff=commit.patch,
            changed_files=commit.files, detected_languages=languages,
            analysis=AnalysisConfiguration(model_id=selection.candidate.replace("_", "-"),
                                           model_version=selection.version),
        )
    except ValidationError:
        raise HTTPException(422, "Invalid commit input or size limit exceeded") from None
    return CanonicalInput(
        organization_id=repo.organization_id, repository_id=repo.id, commit_sha=source.commit_id,
        parent_sha=commit.parents[0], mode=selection.mode, message=source.message,
        patch=source.unified_diff, changed_files=source.changed_files,
        detected_languages=source.detected_languages, message_bytes=len(source.message.encode()),
        patch_bytes=len(source.unified_diff.encode()),
    )


def bind(repo: Repository, commit_sha: str, selection: ModelSelection, registry: Registry):
    pin = PINS.get(selection.candidate)
    if pin is None:
        raise HTTPException(404, "Unknown candidate")
    if selection.version != pin.version:
        raise HTTPException(409, "Candidate version mismatch")
    if selection.mode != pin.mode:
        raise HTTPException(422, "Unsupported input mode")
    model = registry.find(pin.catalog_id, PUBLIC_VERSION)
    if model is None or catalog_candidate(model, registry.registry_version) != selection.candidate:
        raise HTTPException(503, "Authoritative catalog mapping unavailable")
    source = resolve_input(repo, commit_sha, selection)
    compatibility = resolve_compatibility(model, source.detected_languages, repo.preferred_language)
    if compatibility.status == "unsupported":
        raise HTTPException(422, "Unsupported language")
    summary = ScanBindingOut(
        candidate=selection.candidate, version=pin.version, mode=pin.mode,
        input_sha256=source.digest(), parent_sha=source.parent_sha,
        detected_languages=source.detected_languages, compatibility=compatibility.status,
        reason=compatibility.reason_code, development_profile=pin.development_profile,
    )
    return {
        "summary": summary.model_dump(mode="json"),
        "input": source.model_dump(mode="json", exclude={"message", "patch"}),
        "model": {
            **pin.model_dump(mode="json"), "candidate": selection.candidate,
            "catalog_version": PUBLIC_VERSION, "registry_version": CATALOG_VERSION,
            "mapping_version": "commit-bindings-v1", "scope": model.evidence_type.value,
            "mapping_sha256": MAPPING_SHA256,
            "target": model.prediction_target.value, "route": "historical_prefix",
            "scientific_registry_sha256": PINNED["transformers"][2],
            "development_summary_sha256": SUMMARY_SHA256,
        },
    }
