"""Development replay callable for a separately authorized isolated operator job."""

import base64
import binascii
import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
import json
import math
import os
from pathlib import Path
import re

from app.intelligence.recovery.archive import RecoveryError, no_redirect, safe_open
from app.intelligence.recovery.verification import parse_json
from offline import HERE, MAX_PATCH, MODEL, THRESHOLDS, VERSION

COHORT = "development_validation"
ROWS = 323
REPOSITORIES = 63
MANIFEST_HASH = "1e284c9c6647b615fce51a9bb33a9da7112edf0fca33bdbb72d866e818ab15c1"
PREDICTION_HASH = "4cc0905bca894fa9f97f709d83eed9d387b8e91d02fc5947a64c0c2894430bc5"
E11_TOLERANCE = 0.0001


@dataclass(frozen=True)
class FileApproval:
    path: Path
    sha256: str


@dataclass(frozen=True)
class ReplayApproval:
    """Created by an operator from a reviewed job policy, never from fixture input."""
    cohort: str
    review_reference: str
    manifest: FileApproval
    predictions: FileApproval
    patches: FileApproval
    provenance: FileApproval
    extraction_review_reference: str
    numerical_review_reference: str
    model_id: str
    model_version: str
    artifact_sha256: dict
    max_absolute_difference: float
    device: str
    precision: str
    batch_size: int
    runtime: dict
    evidence_output: Path


def approved_path(path, approval):
    path = Path(path)
    if (not path.is_absolute() or ".." in path.parts or path != approval.path
        or no_redirect(path) != path or not re.fullmatch("[0-9a-f]{64}", approval.sha256)):
        raise RecoveryError("unauthorized_replay_path")
    return path


def approved_bytes(path, approval, limit):
    path = approved_path(path, approval)
    with safe_open(path) as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit or hashlib.sha256(raw).hexdigest() != approval.sha256:
        raise RecoveryError("replay_fixture_hash_mismatch")
    return raw


def key_rows(rows):
    result = {}
    for row in rows:
        key = (row["repo"], row["commit_id"])
        if key in result or row["label"] not in ("0", "1"):
            raise RecoveryError("invalid_replay_rows")
        result[key] = row
    if len(result) != ROWS or len({repo for repo, _ in result}) != REPOSITORIES:
        raise RecoveryError("unexpected_replay_allocation")
    return result


def compare(candidate, reference, tolerance):
    if (not candidate or candidate.keys() != reference.keys()
        or not math.isfinite(tolerance) or not 0 < tolerance <= 1
        or any(not math.isfinite(score) or not 0 <= score <= 1
               for scores in (candidate, reference) for score in scores.values())):
        raise RecoveryError("invalid_replay_comparison")
    differences = [abs(score - reference[key]) for key, score in candidate.items()]
    return {
        "max_absolute_difference": max(differences),
        "mean_absolute_difference": math.fsum(differences) / len(differences),
        "predeclared_max_absolute_difference": tolerance,
        "numerical_acceptance": max(differences) <= tolerance,
        "classification_agreement": {
            name: sum((score >= threshold) == (reference[key] >= threshold)
                      for key, score in candidate.items()) / len(candidate)
            for name, threshold in THRESHOLDS.items() if threshold is not None
        },
    }


def reviewed_reference(value):
    return isinstance(value, str) and bool(value.strip())


def validate_development_records(package, allocation, fields):
    if (not isinstance(package.get("records"), list) or len(package["records"]) != ROWS):
        raise RecoveryError("unexpected_replay_allocation")
    records = {}
    for row in package["records"]:
        if not isinstance(row, dict) or row.keys() != fields | {"repo", "commit_id"}:
            raise RecoveryError("invalid_replay_record_schema")
        key = (row["repo"], row["commit_id"])
        if key in records or key not in allocation:
            raise RecoveryError("unauthorized_replay_record")
        records[key] = row
    if records.keys() != allocation.keys():
        raise RecoveryError("replay_identity_mismatch")
    return records


def replay(model, *, approval, manifest, predictions, patches, provenance):
    if (approval.cohort != COHORT or not reviewed_reference(approval.review_reference)
        or approval.manifest.sha256 != MANIFEST_HASH or approval.predictions.sha256 != PREDICTION_HASH):
        raise RecoveryError("unauthorized_replay_allocation")
    if (not reviewed_reference(approval.numerical_review_reference)
        or approval.max_absolute_difference != E11_TOLERANCE):
        raise RecoveryError("unapproved_numerical_acceptance_policy")
    if (not reviewed_reference(approval.extraction_review_reference) or model.attestation != "approved"
        or (approval.model_id, approval.model_version) != (MODEL, VERSION)
        or (model.model_id, model.model_version) != (approval.model_id, approval.model_version)
        or model.hashes != approval.artifact_sha256 or model.device != approval.device
        or model.runtime != approval.runtime or (approval.precision, approval.batch_size) != ("float32", 1)
        or (model.precision, model.batch_size) != (approval.precision, approval.batch_size)):
        raise RecoveryError("replay_policy_precondition_failed")
    paths = (manifest, predictions, patches, provenance)
    approvals = (approval.manifest, approval.predictions, approval.patches, approval.provenance)
    if len({Path(path) for path in paths}) != len(paths):
        raise RecoveryError("unauthorized_replay_path")
    for path, pinned in zip(paths, approvals):
        approved_path(path, pinned)
    output = approval.evidence_output
    if (not output.is_absolute() or ".." in output.parts or output.suffix != ".json"
        or no_redirect(output) != output or output.exists() or not output.parent.is_dir()
        or (HERE.parent.name == "platform" and output.is_relative_to(HERE.parents[1]))):
        raise RecoveryError("invalid_replay_evidence_output")
    try:
        historical_manifest = approved_bytes(manifest, approval.manifest, 4 * 1024**2)
        frozen = approved_bytes(predictions, approval.predictions, 4 * 1024**2)
        fixture = approved_bytes(patches, approval.patches, 32 * 1024**2)
        provenance_bytes = approved_bytes(provenance, approval.provenance, 4 * 1024**2)
        allocation = key_rows(csv.DictReader(StringIO(historical_manifest.decode("utf-8-sig"))))
        prior = key_rows(csv.DictReader(StringIO(frozen.decode("utf-8-sig"))))
        if any(row.get("subset") != "validation" or row.get("patch_valid", "").lower() != "true"
               for row in allocation.values()):
            raise RecoveryError("invalid_validation_manifest")
        package = parse_json(fixture)
        if (not isinstance(package, dict) or package.keys() != {"cohort", "records"}
            or package["cohort"] != COHORT):
            raise RecoveryError("unauthorized_replay_allocation")
        proof = parse_json(provenance_bytes)
        if (not isinstance(proof, dict) or proof.keys() != {
                "schema_version", "cohort", "validation_manifest_sha256", "extraction_review_reference", "records"
            } or proof["schema_version"] != "1" or proof["cohort"] != COHORT
            or proof["validation_manifest_sha256"] != MANIFEST_HASH
            or proof["extraction_review_reference"] != approval.extraction_review_reference):
            raise RecoveryError("invalid_fixture_provenance")
        patch_rows = validate_development_records(package, allocation, {"patch_base64"})
        proof_rows = validate_development_records(proof, allocation, {"patch_sha256", "extraction_evidence_sha256"})
        records = {}
        for key, row in patch_rows.items():
            raw = base64.b64decode(row["patch_base64"], validate=True)
            if len(raw) > MAX_PATCH or len(raw) != int(allocation[key]["patch_bytes"]) or b"diff --git " not in raw:
                raise RecoveryError("invalid_replay_patch")
            if (hashlib.sha256(raw).hexdigest() != proof_rows[key]["patch_sha256"]
                or not re.fullmatch("[0-9a-f]{64}", proof_rows[key]["extraction_evidence_sha256"])):
                raise RecoveryError("patch_provenance_mismatch")
            records[key] = raw
        if allocation.keys() != prior.keys() or allocation.keys() != records.keys():
            raise RecoveryError("replay_identity_mismatch")
        reference = {}
        for key, row in prior.items():
            score = float(row["probability_positive"])
            if (not math.isfinite(score) or not 0 <= score <= 1 or row["label"] != allocation[key]["label"]
                or int(row["predicted"]) != int(score >= THRESHOLDS["historical_baseline"])):
                raise RecoveryError("invalid_historical_prediction")
            reference[key] = score
    except RecoveryError:
        raise
    except (OSError, ValueError, KeyError, TypeError, binascii.Error, csv.Error):
        raise RecoveryError("invalid_replay_fixture") from None
    candidate = {key: model.infer(raw)["class_scores"][1] for key, raw in records.items()}
    report = {
        **compare(candidate, reference, approval.max_absolute_difference),
        "cohort": COHORT, "rows": ROWS, "repositories": REPOSITORIES,
        "artifact_sha256": model.hashes,
        "fixture_sha256": {name: pinned.sha256 for name, pinned in zip(
            ("manifest", "predictions", "patches", "provenance"), approvals
        )},
        "model_id": model.model_id, "model_version": model.model_version,
        "review_reference": approval.review_reference,
        "extraction_review_reference": approval.extraction_review_reference,
        "numerical_review_reference": approval.numerical_review_reference,
        "device": model.device, "precision": model.precision, "batch_size": model.batch_size,
        "runtime": model.runtime, "thresholds": THRESHOLDS, "platform_inference_approved": False,
    }
    evidence = {**report, "records": [
        {"repo": key[0], "commit_id": key[1], "candidate_score": score,
         "historical_score": reference[key], "signed_difference": score - reference[key],
         "absolute_difference": abs(score - reference[key])}
        for key, score in sorted(candidate.items())
    ]}
    try:
        # Exclusive creation preserves existing evidence. The destination is operator-controlled.
        def owner_only(path, flags):
            return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), 0o600)

        serialized = json.dumps(evidence, allow_nan=False)
        with open(output, "x", encoding="utf-8", opener=owner_only) as stream:
            stream.write(serialized + "\n")
    except (OSError, ValueError):
        raise RecoveryError("replay_evidence_write_failed") from None
    return report
