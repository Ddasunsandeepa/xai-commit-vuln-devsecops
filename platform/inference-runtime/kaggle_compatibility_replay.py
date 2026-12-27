"""Verify and run one operator-approved, development-only Kaggle compatibility replay."""
import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import time
from zipfile import ZipFile

MANIFEST = "graphcodebert-code-private-package.manifest.json"
MANIFEST_SHA = "ea70f44d3a5bd1c9e55c6e92c1facf9035ea649121bc212666bf7a1b74f2f6a9"
CANDIDATE = "graphcodebert_code"
VERSION = "e12-original-v1"
ENVELOPE = {"peak_reserved_bytes": 3145728000, "minimum_free_bytes": 524288000, "timeout_seconds": 600}
STAGES = ("parity", "checkpoint", "resources", "historical", "platform")
EVIDENCE = ("K1.json", "K2.json", "K3.json")
PROBE = "kaggle_environment_probe.py"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def parse(raw):
    def unique(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("duplicate_json_key")
        return value
    def reject(value):
        raise ValueError(f"invalid_json_constant: {value}")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def require(condition, error):
    if not condition:
        raise ValueError(error)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_stream(stream, pin, output=None):
    digest = hashlib.sha256()
    length = 0
    while chunk := stream.read(1024**2):
        length += len(chunk)
        require(length <= pin["bytes"], "payload_size_exceeded")
        digest.update(chunk)
        if output is not None:
            output.write(chunk)
    require(length == pin["bytes"] and digest.hexdigest() == pin["sha256"], "payload_fingerprint_mismatch")


def verify_archive(path, approved_sha, target=None):
    require(file_sha(path) == approved_sha, "transport_fingerprint_mismatch")
    with ZipFile(path) as archive:
        members = archive.infolist()
        names = [item.filename for item in members]
        require(len(names) == len(set(names)) == 21, "unexpected_archive_member_count")
        for item in members:
            name = item.filename
            parts = PurePosixPath(name).parts
            mode = stat.S_IFMT(item.external_attr >> 16)
            require(parts and "/".join(parts) == name and not name.startswith("/")
                    and ".." not in parts and ":" not in name and "\\" not in name
                    and item.orig_filename == name and not item.is_dir() and not (item.external_attr & 0x10)
                    and mode in (0, stat.S_IFREG)
                    and not (item.flag_bits & 1), "unsafe_archive_member")
        require(MANIFEST in names and archive.getinfo(MANIFEST).file_size == 4196,
                "manifest_size_mismatch")
        raw = archive.read(MANIFEST)
        require(sha(raw) == MANIFEST_SHA, "manifest_fingerprint_mismatch")
        manifest = parse(raw)
        pins = manifest["files"]
        require(set(names) == {MANIFEST, *pins} and sum(item.file_size for item in members) == 517555410,
                "archive_inventory_mismatch")
        if target is not None:
            target.mkdir()
            (target / MANIFEST).write_bytes(raw)
        for name, pin in pins.items():
            require(archive.getinfo(name).file_size == pin["bytes"], "archive_member_size_mismatch")
            with archive.open(name) as stream:
                if target is None:
                    verify_stream(stream, pin)
                else:
                    output = target / name
                    output.parent.mkdir(exist_ok=True, parents=True)
                    with output.open("xb") as out:
                        verify_stream(stream, pin, out)
    return manifest


def verify_tree(root):
    raw = (root / MANIFEST).read_bytes()
    require(sha(raw) == MANIFEST_SHA, "manifest_fingerprint_mismatch")
    manifest = parse(raw)
    entries = list(root.rglob("*"))
    require(all(not p.is_symlink() and (p.is_file() or p.is_dir()) for p in entries),
            "unsafe_package_entry")
    require({p.relative_to(root).as_posix() for p in entries if p.is_file()}
            == {MANIFEST, *manifest["files"]}, "unexpected_package_file")
    for name, pin in manifest["files"].items():
        with (root / name).open("rb") as stream:
            verify_stream(stream, pin)
    return manifest


def policy_template(manifest, archive_sha):
    paths = manifest["files"]
    return {
        "schema_version": 1, "scope": "kaggle_t4_development_compatibility_only",
        "candidate": CANDIDATE, "model_version": VERSION,
        "manifest_sha256": MANIFEST_SHA, "archive_sha256": archive_sha,
        "runtime_sha256": {name: pin["sha256"] for name, pin in paths.items() if name.startswith("runtime/")},
        "packaged_evidence_and_source_sha256": {name: pin["sha256"] for name, pin in paths.items()
                                                if not name.startswith("runtime/")},
        "host_only_pins": manifest["host_only_pins"],
        "orchestration_sha256": file_sha(Path(__file__)),
        "environment_probe_sha256": file_sha(Path(__file__).with_name(PROBE)),
        "review_reference": None, "gpu_uuid": None, "environment_sha256": dict.fromkeys(EVIDENCE),
        "resource_envelope": ENVELOPE,
        "contract": {"rows": 323, "repositories": 63, "batch_size": 4, "batches": 81, "final_batch": 3,
                     "max_length": 256, "message_budget": 64, "patch_prefix_bytes": 32768,
                     "autocast": "cuda_fp16", "softmax": "fp32", "positive_column": 1,
                     "threshold": 0.5, "max_absolute_error": 0.0001,
                     "classification_disagreements": 0, "exact_token_and_mask_parity": True},
    }


def validate_bindings(policy, manifest):
    expected = policy_template(manifest, policy["archive_sha256"])
    for key in ("review_reference", "gpu_uuid", "environment_sha256"):
        expected[key] = policy[key]
    require(canonical(policy) == canonical(expected), "execution_policy_binding_mismatch")


def load_approval(path, fingerprint, folder):
    import re
    raw = path.read_bytes()
    require(sha(raw) == fingerprint, "unapproved_policy_fingerprint")
    policy = parse(raw)
    require(isinstance(policy["review_reference"], str) and policy["review_reference"].strip()
            and re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", policy["gpu_uuid"])
            and set(policy["environment_sha256"]) == set(EVIDENCE), "incomplete_environment_review")
    evidence = {}
    for name in EVIDENCE:
        raw = (folder / name).read_bytes()
        require(sha(raw) == policy["environment_sha256"][name], "environment_evidence_fingerprint_mismatch")
        evidence[name] = parse(raw)
        require(isinstance(evidence[name], dict) and evidence[name], "invalid_environment_evidence")
    return policy, evidence


def stable(probe):
    keys = ("python", "python_abi", "platform", "os_release", "libc", "torch", "torch_cuda_build",
            "cudnn_version", "torch_build_config", "cuda_available", "packages", "native_cuda_packages",
            "package_identities", "backend")
    return {key: probe[key] for key in keys}


def validate_imported_packages(probe):
    expected = {
        "torch": "2.11.0+cu130", "transformers": "5.20.2", "tokenizers": "0.23.3",
        "safetensors": "0.8.0", "huggingface-hub": "1.33.0", "numpy": "2.1.3",
        "pandas": "2.3.3", "scikit-learn": "1.6.1", "triton": "3.6.0",
    }
    identities = probe["package_identities"]
    require(set(identities) == set(expected), "incomplete_package_identity_evidence")
    for name, version in expected.items():
        imported = identities[name]["imported"]
        require(imported.get("version") == version and bool(imported.get("file")),
                f"unexpected_imported_version: {name} expected {version}, observed {imported.get('version')}")


def driver_rows():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"], text=True, timeout=15)
    return [tuple(cell.strip() for cell in line.split(",")) for line in result.splitlines()]


def probe_runtime(policy, evidence, env):
    expected = evidence["K2.json"]
    actual = parse(subprocess.check_output([sys.executable, "-I", str(Path(__file__).with_name(PROBE))],
                                           env=env, timeout=60))
    require(stable(expected) == stable(actual), "stable_kaggle_environment_changed")
    require(actual["python"].startswith("3.13.16 ") and actual["python_abi"] == "cpython-313-x86_64-linux-gnu"
            and actual["torch"] == "2.11.0+cu130" and actual["torch_cuda_build"] == "13.0"
            and actual["cudnn_version"] == 92700, "unexpected_compatibility_profile")
    validate_imported_packages(actual)
    selected = [device for device in actual["devices"] if device["index"] == 0]
    reviewed = [{k: d[k] for k in ("name", "compute_capability", "total_bytes")} for d in expected["devices"]]
    require(len(reviewed) == 2 and len(actual["devices"]) == len(selected) == 1, "unexpected_device_count")
    device = selected[0]
    require({k: device[k] for k in reviewed[0]} in reviewed
            and device["name"] == "Tesla T4" and device["compute_capability"] == [7, 5]
            and device["free_bytes"] >= ENVELOPE["minimum_free_bytes"], "device_or_free_memory_mismatch")
    smi = driver_rows()
    matches = [row for row in smi if row[0] == policy["gpu_uuid"]]
    require(len(matches) == 1 and matches[0][1] in {"Tesla T4", "NVIDIA Tesla T4"}
            and matches[0][2] == "580.178.04", "approved_gpu_or_driver_mismatch")
    reviewed_capability = evidence["K3.json"]
    capability = parse(subprocess.check_output(
        [sys.executable, "-I", str(Path(__file__).resolve()), "capability"], env=env, timeout=60))
    require(reviewed_capability == capability and capability["gpu_uuid"] == policy["gpu_uuid"],
            "synthetic_capability_evidence_mismatch")
    return {"stable": stable(actual), "device": device, "driver": matches[0], "capability": capability}


def capability_probe():
    import torch
    require(torch.cuda.device_count() == 1, "capability_requires_one_visible_device")
    observed = {}
    for dtype in (torch.float32, torch.float16):
        matrix = torch.ones((64, 64), device="cuda:0", dtype=dtype)
        result = matrix @ matrix
        torch.cuda.synchronize(0)
        require(result.dtype == dtype and bool((result == 64).all().item()), "synthetic_cuda_check_failed")
        observed[str(dtype)] = "passed"
    matrix = torch.ones((64, 64), device="cuda:0", dtype=torch.float32)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        result = matrix @ matrix
    torch.cuda.synchronize(0)
    require(result.dtype == torch.float16 and bool((result == 64).all().item()), "synthetic_autocast_failed")
    observed["cuda_fp16_autocast"] = "passed"
    return {"gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "name": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)), "torch": torch.__version__,
            "cuda_build": torch.version.cuda, "synthetic_cuda": observed}


def identity_rows(records):
    require(all(row.keys() == {"repo", "commit_id", "message", "patch"} for row in records),
            "unexpected_worker_input_fields")
    identities = [(row["repo"], row["commit_id"]) for row in records]
    require(len(identities) == len(set(identities)) == 323 and identities == sorted(identities)
            and len({repo for repo, _ in identities}) == 63, "unexpected_identity_inventory")
    return identities


def reference_contract(reference, keys):
    require(len(reference) == 81 and [len(batch["identities"]) for batch in reference] == [4]*80 + [3]
            and [tuple(row) for batch in reference for row in batch["identities"]] == keys,
            "unexpected_reference_identity_inventory")
    return sha(canonical(reference))


def mapped_path(root, value):
    return root / "runtime" if value == "/checkpoint" else Path(value)


def child(root, stage):
    # Bind only the two worker-local Path constructors at the Docker mount constant.
    sys.path[:0] = [str(root / "code"), str(root / "libphase")]
    import platform_worker
    import numerical_diagnostic_worker as diagnostic
    for module in (platform_worker, diagnostic):
        module.Path = lambda value: mapped_path(root, value)
    records = parse((root / "inputs/validation-unlabeled.json").read_bytes())
    keys = identity_rows(records)
    reference = parse((root / "native-reference/reference.json").read_bytes())
    reference_sha = reference_contract(reference, keys)
    inv = parse((root / "reviewed/inventory.json").read_bytes())
    require((inv["candidate"], inv["model_version"], inv["subset"], inv["review_status"])
            == (CANDIDATE, VERSION, "validation", "approved")
            and [(r["repo"], r["commit_id"]) for r in inv["inputs"]] == keys, "reviewed_inventory_mismatch")
    sources = {f"src/{name}": base64.b64encode((root / "historical" / name).read_bytes()).decode("ascii")
               for name in ("train_codejit_codebert.py", "run_codejit_large_baselines.py")}
    job = {
        "stage": "replay" if stage in ("historical", "platform") else stage,
        "candidate": CANDIDATE, "model_version": VERSION,
        "runtime_sha256": [(name.removeprefix("runtime/"), value) for name, value in inv["artifact_sha256"].items()],
        "inputs": inv["inputs"], "device": "Tesla T4", "sources": sources, "records": records,
        "token_reference_sha256": reference_sha,
        "historical_source": base64.b64encode((root / "historical/codejit_e12_transformer_replay.py")
                                              .read_bytes()).decode("ascii"),
        "unpadded_id_sha256": [platform_worker.digest_json(seq) for batch in reference for seq in batch["pre_pad_ids"]],
        "padded_batch_sha256": [platform_worker.digest_json({key: batch[key] for key in ("input_ids", "attention_mask")})
                                for batch in reference],
    }
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from unittest.mock import patch
    tokenizer_classes = set()
    original_tokenizer = AutoTokenizer.from_pretrained

    def load_tokenizer(*args, **kwargs):
        tokenizer = original_tokenizer(*args, **kwargs)
        tokenizer_classes.add(type(tokenizer).__name__)
        return tokenizer

    original_model = AutoModelForSequenceClassification.from_pretrained

    def load_historical(*args, **kwargs):
        require(kwargs.get("use_safetensors") is True and kwargs.get("local_files_only") is True
                and kwargs.get("trust_remote_code") is False, "unsafe_historical_checkpoint_load")
        model, info = original_model(*args, **kwargs, output_loading_info=True)
        require(all(not info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")),
                "historical_checkpoint_diagnostics_failed")
        return model

    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == "Tesla T4"
            and torch.cuda.get_device_capability(0) == (7, 5), "worker_device_mismatch")
    idle = torch.cuda.mem_get_info(0)[0]
    torch.cuda.reset_peak_memory_stats(0)
    with patch.object(AutoTokenizer, "from_pretrained", side_effect=load_tokenizer):
        if stage == "historical":
            with patch.object(AutoModelForSequenceClassification, "from_pretrained", side_effect=load_historical):
                result = diagnostic.diagnostic({"path": stage, "job": job})
        elif stage == "platform":
            result = diagnostic.diagnostic({"path": stage, "job": job})
        else:
            result = platform_worker.worker(job)
    torch.cuda.synchronize(0)
    return {"result": result, "reference_sha256": reference_sha, "tokenizer_classes": sorted(tokenizer_classes),
            "memory": {"idle_free_bytes": idle, "end_free_bytes": torch.cuda.mem_get_info(0)[0],
                       "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
                       "peak_allocated_bytes": torch.cuda.max_memory_allocated(0)}}


def number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def validate_stage(stage, payload, keys, reference_sha):
    result = payload["result"]
    elapsed = payload["seconds"]
    memory = payload["memory"]
    require(number(elapsed) and elapsed <= ENVELOPE["timeout_seconds"]
            and all(type(memory[key]) is int and memory[key] >= 0 for key in
                    ("idle_free_bytes", "end_free_bytes", "peak_reserved_bytes", "peak_allocated_bytes"))
            and memory["peak_allocated_bytes"] <= memory["peak_reserved_bytes"] <= ENVELOPE["peak_reserved_bytes"]
            and min(memory["idle_free_bytes"], memory["end_free_bytes"]) >= ENVELOPE["minimum_free_bytes"]
            and payload["reference_sha256"] == reference_sha, "stage_resource_or_reference_gate_failed")
    if stage == "parity":
        require(result == {"batches": 81, "rows": 323, "token_reference_sha256": reference_sha},
                "token_or_mask_parity_failed")
    elif stage == "checkpoint":
        require(result == {"loaded": True, "loading_diagnostics": "clean"}, "checkpoint_gate_failed")
    elif stage == "resources":
        require(result["sample_token_lengths"][-1] == 256
                and result["peak_reserved_bytes"] <= ENVELOPE["peak_reserved_bytes"]
                and result["after_inference_free_bytes"] >= ENVELOPE["minimum_free_bytes"]
                and number(result["seconds"]) and number(result["estimated_replay_seconds"])
                and result["seconds"] + result["estimated_replay_seconds"] <= ENVELOPE["timeout_seconds"],
                "batch_four_resource_gate_failed")
    else:
        rows = result["predictions"]
        require(result["path"] == stage and sha(canonical(rows)) == result["predictions_sha256"]
                and [(row["repo"], row["commit_id"]) for row in rows] == keys
                and all(row.keys() == {"repo", "commit_id", "probability"} and number(row["probability"])
                        and row["probability"] <= 1 for row in rows), "probability_or_identity_validation_failed")
        forward = result["first_forward"]
        require(forward["autocast"] is True and forward["autocast_dtype"] == "torch.float16"
                and forward["training"] is False and forward["gradients"] is False
                and forward["parameter_devices"] == ["cuda:0"]
                and forward["parameter_dtypes"] == ["torch.float32"], "unexpected_forward_contract")


def write_json(path, data):
    raw = canonical(data)
    with path.open("xb") as stream:
        stream.write(raw)
    return sha(raw)


def child_environment(uuid):
    return {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"}


def run(args):
    policy, evidence = load_approval(args.policy, args.policy_sha256, args.evidence)
    require(args.output.parent.resolve() == Path("/kaggle/working"), "output_requires_kaggle_working")
    require(not args.output.exists(), "run_directory_already_exists")
    manifest = verify_archive(args.archive, policy["archive_sha256"])
    validate_bindings(policy, manifest)
    env = child_environment(policy["gpu_uuid"])
    runtime = probe_runtime(policy, evidence, env)
    args.output.mkdir()
    package = args.output / "private-work"
    hashes = {}
    stage = "package"
    prior = {}
    try:
        verify_archive(args.archive, policy["archive_sha256"], package)
        verify_tree(package)
        keys = identity_rows(parse((package / "inputs/validation-unlabeled.json").read_bytes()))
        reference_sha = reference_contract(parse((package / "native-reference/reference.json").read_bytes()), keys)
        hashes["environment.json"] = write_json(args.output / "environment.json", runtime)
        for stage in STAGES:
            payload = None
            started = time.monotonic()
            with (args.output / f"{stage}.private.log").open("xb") as logs:
                completed = subprocess.run(
                    [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "_child", str(package), stage,
                     str(args.policy.resolve()), args.policy_sha256, str(args.evidence.resolve())],
                    env=env, capture_output=True, timeout=ENVELOPE["timeout_seconds"], check=False,
                )
                logs.write(completed.stderr)
            require(completed.returncode == 0, f"{stage}_execution_failed")
            payload = parse(completed.stdout)
            payload["seconds"] = time.monotonic() - started
            validate_stage(stage, payload, keys, reference_sha)
            name = f"{stage}.json"
            hashes[name] = write_json(args.output / name, {
                "stage": stage, "status": "passed", "candidate": CANDIDATE, "model_version": VERSION,
                "policy_sha256": args.policy_sha256, "prior_receipts": prior,
                "environment_sha256": hashes["environment.json"], "payload": payload,
            })
            prior[stage] = hashes[name]
    except Exception as exc:
        write_json(args.output / "failure.json", {"stage": stage, "status": "failed",
                   "policy_sha256": args.policy_sha256, "completed": hashes, "error": type(exc).__name__,
                   "observations": payload if stage in STAGES else None})
        raise
    finally:
        if package.exists():
            shutil.rmtree(package)
    print(write_json(args.output / "index.json", {"policy_sha256": args.policy_sha256, "files": hashes}))


def verify_export(root, fingerprint, policy_sha, keys, reference, policy, evidence):
    raw = (root / "index.json").read_bytes()
    require(sha(raw) == fingerprint, "export_index_fingerprint_mismatch")
    index = parse(raw)
    names = {"environment.json", *(f"{stage}.json" for stage in STAGES)}
    require(index["policy_sha256"] == policy_sha and set(index["files"]) == names, "export_inventory_mismatch")
    files = {}
    for name, pin in index["files"].items():
        raw = (root / name).read_bytes()
        require(sha(raw) == pin, "export_file_fingerprint_mismatch")
        files[name] = parse(raw)
    environment = files["environment.json"]
    require(environment["driver"] == [policy["gpu_uuid"], environment["driver"][1], "580.178.04"]
            and environment["driver"][1] in {"Tesla T4", "NVIDIA Tesla T4"}
            and environment["device"]["name"] == "Tesla T4"
            and environment["device"]["compute_capability"] == [7, 5]
            and environment["stable"] == stable(evidence["K2.json"])
            and environment["capability"] == evidence["K3.json"], "export_environment_mismatch")
    reference_sha = reference_contract(reference, keys)
    prior = {}
    results = {}
    for stage in STAGES:
        name = f"{stage}.json"
        receipt = files[name]
        binding = {"stage": stage, "status": "passed", "candidate": CANDIDATE, "model_version": VERSION,
                   "policy_sha256": policy_sha, "prior_receipts": prior,
                   "environment_sha256": index["files"]["environment.json"], "payload": receipt["payload"]}
        require(receipt == binding, "export_receipt_chain_mismatch")
        validate_stage(stage, receipt["payload"], keys, reference_sha)
        results[stage] = receipt["payload"]["result"]
        prior[stage] = index["files"][name]
    return results


def main():
    if sys.argv[1:] == ["capability"]:
        print(canonical(capability_probe()).decode())
        return
    if len(sys.argv) == 7 and sys.argv[1] == "_child":
        package, stage, policy_path, pin, evidence = sys.argv[2:]
        root = Path(package).resolve()
        policy, _ = load_approval(Path(policy_path), pin, Path(evidence))
        validate_bindings(policy, verify_tree(root))
        require(stage in STAGES and os.environ.get("CUDA_VISIBLE_DEVICES") == policy["gpu_uuid"],
                "unauthorized_child_binding")
        # Keep historical worker progress messages away from the JSON transport.
        from contextlib import redirect_stdout
        with redirect_stdout(sys.stderr):
            payload = child(root, stage)
        print(canonical(payload).decode())
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

