"""Run one explicitly approved offline native prefix verification stage."""
import argparse
import base64
from dataclasses import asdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import uuid

BACKEND = Path(__file__).resolve().parents[1]
RUNTIME = BACKEND.parent / "inference-runtime"
sys.path[:0] = [str(BACKEND), str(RUNTIME)]
from app.intelligence.recovery.archive import no_redirect, safe_open
from app.intelligence.recovery.verification import parse_json, read_json
from app.intelligence.scientific_registry import PINNED, ROOT, load_scientific_registry
from authoritative_prefix import (
    THRESHOLD, TOLERANCE, UnlabeledCommit, approved_identity, load_operator_inventory, verify_runtime_mount,
)
from native_prefix_worker import PAYLOAD_LIMIT, REPLAY_SHA, digest_json
from smoke import IMAGE
from tokenizer_parity import SOURCE_PATHS
from scripts.audit_development_extraction import METADATA_LIMIT, audit_pair
from scripts.stage_scientific_artifacts import destination, external
from scripts.verify_prefix_evidence import RECORDS, frozen_allocations, rows, verify_predictions

STAGES = ("capability", "inventory", "reference", "parity", "checkpoint", "resources", "replay")
DEVICE = {"local": "NVIDIA GeForce GTX 1650 with Max-Q Design", "historical": "Tesla T4"}
VERSIONS = {
    "local": {"python": "3.10.22", "cuda_build": "12.6", "torch": "2.14.1+cu126",
              "transformers": "5.18.0", "numpy": "2.2.6", "pandas": "2.3.3",
              "tokenizers": "0.23.2", "safetensors": "0.8.0", "huggingface-hub": "1.33.0"},
    "historical": {"python": "3.13.15", "cuda_build": "12.8", "torch": "2.11.0+cu128",
                   "transformers": "5.16.1", "numpy": "2.1.3", "pandas": "2.3.3"},
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def hash_string(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def read_pinned(path, digest, limit):
    with safe_open(external(path)) as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit or sha(raw) != digest:
        raise ValueError("reviewed_input_fingerprint_mismatch")
    return raw


def validate_approval(policy, stage, candidate):
    required = {"schema_version", "stage", "candidate", "profile", "image", "review_reference",
                "inventory_sha256", "semantic_sha256", "prior_receipts", "source_sha256", "resource_envelope"}
    if (not isinstance(policy, dict) or policy.keys() != required or policy["schema_version"] != 1
        or policy["stage"] != stage or policy["candidate"] != candidate
        or policy["profile"] not in DEVICE or not isinstance(policy["image"], str)
        or not policy["image"].startswith("sha256:") or not hash_string(policy["image"][7:])
        or (policy["profile"] == "local" and policy["image"] != IMAGE)
        or not isinstance(policy["review_reference"], str) or not policy["review_reference"].strip()
        or not hash_string(policy["inventory_sha256"]) or not hash_string(policy["source_sha256"])):
        raise ValueError("invalid_stage_approval")
    envelope = policy["resource_envelope"]
    if (not isinstance(envelope, dict) or envelope.keys() != {"peak_reserved_bytes", "minimum_free_bytes", "timeout_seconds"}
        or any(type(value) is not int or value <= 0 for value in envelope.values())
        or envelope["timeout_seconds"] > 600):
        raise ValueError("invalid_reviewed_resource_envelope")
    prior = policy["prior_receipts"]
    if not isinstance(prior, dict) or prior.keys() != set(STAGES[:STAGES.index(stage)]) or not all(
        hash_string(value) for value in prior.values()
    ):
        raise ValueError("missing_reviewed_stage_receipts")
    if stage in {"checkpoint", "resources", "replay"}:
        if not hash_string(policy["semantic_sha256"]):
            raise ValueError("missing_semantic_review")
    elif policy["semantic_sha256"] is not None:
        raise ValueError("unexpected_semantic_review")


def binding(policy):
    return {key: policy[key] for key in ("candidate", "profile", "image", "inventory_sha256",
                                       "source_sha256", "resource_envelope")}


def source_digest():
    paths = [Path(__file__), Path(__file__).with_name("audit_development_extraction.py"),
             Path(__file__).with_name("verify_prefix_evidence.py"),
             Path(__file__).with_name("stage_scientific_artifacts.py"),
             Path(__file__).with_name("reconcile_scientific_artifacts.py"),
             BACKEND / "app/intelligence/scientific_registry.py", RUNTIME / "synthetic_cuda_probe.py"]
    for path, _ in mounts_for(Path("/checkpoint"))[1:]:
        paths.extend(sorted(path.glob("*.py")) if path.is_dir() else [path])
    return digest_json({path.relative_to(ROOT).as_posix(): sha(no_redirect(path).read_bytes()) for path in paths})


def approved_receipts(directory, policy):
    results = {}
    for stage in STAGES[:STAGES.index(policy["stage"])]:
        item = parse_json(read_pinned(directory / f"{stage}.json", policy["prior_receipts"][stage], 32 * 1024**2))
        expected = {key: policy["prior_receipts"][key] for key in results}
        if (not isinstance(item, dict) or item.get("stage") != stage
            or item.get("binding") != binding(policy) or item.get("status") != "passed"
            or item.get("prior_receipts") != expected
            or (stage in {"checkpoint", "resources"} and item.get("semantic_sha256") != policy["semantic_sha256"])):
            raise ValueError("invalid_stage_receipt_binding")
        results[stage] = item["result"]
    return results


def check_capability(result, profile):
    observed = {**result["packages"], "python": result["python"], "cuda_build": result["cuda_build"]}
    if any(observed.get(name) != version for name, version in VERSIONS[profile].items()):
        raise ValueError("runtime_profile_versions_mismatch")
    if (result["device"] != DEVICE[profile] or result["compute_capability"] != [7, 5]
        or result["fp32"] is not True or result["fp16_autocast"] is not True):
        raise ValueError("runtime_profile_cuda_mismatch")


def validate_semantic(raw, inventory):
    semantic = parse_json(raw)
    if (not isinstance(semantic, dict) or semantic.keys() != {
         "candidate", "model_version", "runtime_sha256", "dataset_labels", "positive_column",
         "historical_threshold", "review_reference", "evidence_sha256"}
        or semantic["candidate"] != inventory.candidate or semantic["model_version"] != inventory.version
        or semantic["runtime_sha256"] != dict(inventory.runtime_sha256)
        or semantic["dataset_labels"] != {"0": "research_negative_label", "1": "research_positive_label"}
        or type(semantic["positive_column"]) is not int or semantic["positive_column"] != 1
        or semantic["historical_threshold"] != THRESHOLD
        or not isinstance(semantic["review_reference"], str) or not semantic["review_reference"].strip()
        or not hash_string(semantic["evidence_sha256"])):
        raise ValueError("invalid_candidate_semantic_review")


def docker_worker(image, payload, mounts=(), timeout=600):
    if len(payload) > PAYLOAD_LIMIT:
        raise ValueError("worker_payload_limit")
    name = "vulnintel-prefix-" + uuid.uuid4().hex
    command = ["docker", "run", "--name", name, "--rm", "-i", "--pull", "never", "--network", "none",
               "--read-only", "--gpus", "device=0", "--memory", "8g", "--cpus", "2", "--pids-limit", "128",
               "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--tmpfs", "/tmp:rw,size=64m",
               "-e", "PYTHONPATH=/libphase", "-e", "HF_HOME=/tmp/hf",
               "--entrypoint", "python"]
    for source, target in mounts:
        path = no_redirect(source)
        if "," in str(path):
            raise ValueError("invalid_mount_path")
        command.extend(("--mount", f"type=bind,source={path},target={target},readonly"))
    script = "/phase/native_prefix_worker.py" if mounts else "-"
    lock = no_redirect(Path(tempfile.gettempdir()).resolve() / "vulnintel-native-prefix.lock")
    with lock.open("x"):
        pass
    try:
        try:
            completed = subprocess.run(command + [image, "-B", script], input=payload, capture_output=True,
                                       check=False, timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False, timeout=30)
            raise ValueError("native_worker_timeout") from None
    finally:
        lock.unlink()
    if completed.returncode:
        raise ValueError("native_worker_failed")
    return parse_json(completed.stdout)


def mounts_for(checkpoint):
    recovery = BACKEND / "app/intelligence/recovery"
    files = ("native_prefix_worker.py", "authoritative_prefix.py", "tokenizer_parity.py",
             "offline.py", "trusted-evidence.v2.json")
    return ((checkpoint, "/checkpoint"), (recovery, "/libphase/app/intelligence/recovery"),
            *((RUNTIME / name, f"/phase/{name}") for name in files))


def historical_sources():
    evidence = read_json(RUNTIME / "trusted-evidence.v2.json")
    return {name: base64.b64encode(subprocess.check_output(
        ["git", "show", f"{evidence['training_evidence_commit']}:{name}"], cwd=ROOT,
    )).decode("ascii") for name in SOURCE_PATHS}


def input_records(validation, inventory):
    records = []
    transport_bytes = 0
    folder = ROOT / RECORDS
    for approval in inventory.inputs:
        identity = approval.repo, approval.commit_id
        entry = validation[identity]
        observed = audit_pair(folder, identity, entry)
        if (not observed["within_replay_transport_limits"]
            or observed["observed_metadata_sha256"] != approval.extraction_evidence_sha256):
            raise ValueError("reviewed_extraction_binding_mismatch")
        with safe_open(folder / f"{entry.key}.json") as stream:
            metadata_raw = stream.read(METADATA_LIMIT + 1)
        if sha(metadata_raw) != approval.extraction_evidence_sha256:
            raise ValueError("reviewed_metadata_changed")
        metadata = parse_json(metadata_raw)
        message = next(metadata[key] for key in ("message", "commit_message", "full_message")
                       if isinstance(metadata.get(key), str) and metadata[key].strip())
        with safe_open(folder / f"{entry.key}.diff.gz") as stream, gzip.GzipFile(fileobj=stream) as zipped:
            patch = zipped.read(entry.patch_bytes + 1)
        if len(patch) != entry.patch_bytes:
            raise ValueError("reviewed_patch_length_mismatch")
        approved_identity(UnlabeledCommit(*identity, message, patch), approval)
        transport_bytes += 4 * ((len(patch) + 2) // 3) + 6 * len(message)
        if transport_bytes > PAYLOAD_LIMIT:
            raise ValueError("worker_payload_limit")
        records.append({"repo": identity[0], "commit_id": identity[1], "message": message,
                        "patch": base64.b64encode(patch).decode("ascii")})
    return records


def ordered_probabilities(predictions, identities):
    if len(predictions) != len(identities):
        raise ValueError("replay_identity_count_mismatch")
    probabilities = []
    for row, identity in zip(predictions, identities):
        if (not isinstance(row, dict) or row.keys() != {"repo", "commit_id", "probability"}
            or (row["repo"], row["commit_id"]) != identity):
            raise ValueError("replay_identity_or_order_mismatch")
        probabilities.append(row["probability"])
    return probabilities


def resource_passed(result, envelope):
    return (result["sample_token_lengths"][-1] == 256
            and result["peak_reserved_bytes"] <= envelope["peak_reserved_bytes"]
            and result["after_inference_free_bytes"] >= envelope["minimum_free_bytes"]
            and result["seconds"] + result["estimated_replay_seconds"] <= envelope["timeout_seconds"])


def replay_comparison(predictions, artifact, item, validation):
    probabilities = ordered_probabilities(predictions, sorted(validation))
    pin, = (pin for pin in item.files if pin.destination == "development/validation_predictions.csv")
    with safe_open(artifact / pin.destination) as stream:
        frozen = stream.read(pin.size + 1)
    verify_predictions(frozen, pin, validation)
    expected = [float(row["probability_positive"]) for row in rows(frozen, {"probability_positive"})]
    if len(probabilities) != 323 or any(type(value) not in (float, int) or not math.isfinite(value)
                                       or not 0 <= value <= 1 for value in probabilities):
        raise ValueError("invalid_replay_scores")
    errors = [abs(actual - reference) for actual, reference in zip(probabilities, expected)]
    disagreements = sum((actual >= THRESHOLD) != (reference >= THRESHOLD)
                        for actual, reference in zip(probabilities, expected))
    return {"rows": len(errors), "max_absolute_difference": max(errors),
            "mean_absolute_difference": math.fsum(errors) / len(errors), "tolerance": TOLERANCE,
            "numerical_acceptance": max(errors) <= TOLERANCE, "classification_disagreements": disagreements,
            "prediction_reference_sha256": pin.sha256,
            "identity_and_order_verified": True, "native_token_and_mask_parity": True,
            "candidate_predictions": predictions}


def execute_stage(args, policy, receipts):
    registry = load_scientific_registry()
    item = registry.find(args.candidate)
    if item.category != "transformers":
        raise ValueError("registry_transformer_required")
    stage = args.stage
    if stage == "capability":
        result = docker_worker(policy["image"], (RUNTIME / "synthetic_cuda_probe.py").read_bytes(),
                               timeout=policy["resource_envelope"]["timeout_seconds"])
        check_capability(result, policy["profile"])
        return result
    check_capability(receipts["capability"], policy["profile"])
    validation = frozen_allocations(registry)["validation"]
    inventory = load_operator_inventory(read_pinned(args.inventory, policy["inventory_sha256"], 1024**2),
                                        trusted_sha256=policy["inventory_sha256"], record=item,
                                        canonical_identities=sorted(validation))
    artifact = destination(args.root, item)
    checkpoint = verify_runtime_mount(artifact / "runtime", inventory)
    if stage == "inventory":
        input_records(validation, inventory)
        return {"rows": len(inventory.inputs), "runtime_files": dict(inventory.runtime_sha256)}
    if policy["semantic_sha256"] is not None:
        validate_semantic(read_pinned(args.semantic, policy["semantic_sha256"], 65536), inventory)
    job = {"stage": stage, "candidate": inventory.candidate, "model_version": inventory.version,
           "runtime_sha256": inventory.runtime_sha256, "inputs": [asdict(row) for row in inventory.inputs],
           "device": DEVICE[policy["profile"]]}
    if stage in {"reference", "parity", "replay"}:
        job["records"] = input_records(validation, inventory)
    if stage != "checkpoint":
        job["sources"] = historical_sources()
    if stage == "reference":
        raw = subprocess.check_output(["git", "show", f"{PINNED['transformers'][0]}:src/codejit_e12_transformer_replay.py"],
                                      cwd=ROOT)
        if sha(raw) != REPLAY_SHA:
            raise ValueError("historical_replay_source_mismatch")
        job["replay_source"] = base64.b64encode(raw).decode("ascii")
    if stage in {"parity", "replay"}:
        reference = receipts["reference"]
        job["token_reference_sha256"] = digest_json(reference["batches"])
        if reference["token_reference_sha256"] != job["token_reference_sha256"]:
            raise ValueError("reference_receipt_digest_mismatch")
    result = docker_worker(policy["image"], json.dumps(job, allow_nan=False).encode(), mounts_for(checkpoint),
                           timeout=policy["resource_envelope"]["timeout_seconds"])
    if stage == "replay":
        if result["token_reference_sha256"] != job["token_reference_sha256"]:
            raise ValueError("worker_replay_reference_mismatch")
        return replay_comparison(result["predictions"], artifact, item, validation)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--candidate", required=True)
    for name in ("root", "evidence-root", "approval"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--semantic", type=Path)
    parser.add_argument("--approval-sha256", required=True)
    args = parser.parse_args()
    try:
        directory = external(args.evidence_root)
        output = no_redirect(directory / f"{args.stage}.json")
        if not directory.is_dir() or output.exists():
            raise ValueError("new_stage_receipt_destination_required")
        policy = parse_json(read_pinned(args.approval, args.approval_sha256, 65536))
        validate_approval(policy, args.stage, args.candidate)
        if policy["source_sha256"] != source_digest():
            raise ValueError("reviewed_executable_source_mismatch")
        if args.stage != "capability" and args.inventory is None:
            raise ValueError("approved_inventory_path_required")
        if policy["semantic_sha256"] is not None and args.semantic is None:
            raise ValueError("approved_semantic_review_path_required")
        receipts = approved_receipts(directory, policy)
        try:
            result = execute_stage(args, policy, receipts)
            passed = args.stage != "replay" or result["numerical_acceptance"] and result["classification_disagreements"] == 0
            if args.stage == "resources":
                passed = resource_passed(result, policy["resource_envelope"])
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
            result = {"failure_type": type(exc).__name__,
                      "reason": str(exc) if re.fullmatch(r"[a-z_]+", str(exc)) else "stage_execution_failed"}
            passed = False
        receipt = {"stage": args.stage, "binding": binding(policy), "status": "passed" if passed else "failed",
                   "approval_sha256": args.approval_sha256, "semantic_sha256": policy["semantic_sha256"],
                   "prior_receipts": policy["prior_receipts"], "result": result, "platform_approval": "disabled"}
        with output.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"Stage rejected or failed ({type(exc).__name__}).\n")
    print(f"{args.stage}: {receipt['status']}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
