"""Candidate-bound Kaggle reference and replay stages for authoritative E12 transformers."""
import argparse
import base64
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import time
from zipfile import ZipFile

# Isolated Python does not put the script directory on sys.path.
HERE = Path(__file__).resolve().parent
SHARED = "kaggle_compatibility_replay.py"
SHARED_SHA = "cf2d6e447d379db022fa2bb10bc0f1dc1c44fb20a2f4d8fe09edf4cb7d41456e"
if hashlib.sha256((HERE / SHARED).read_bytes()).hexdigest() != SHARED_SHA:
    raise ValueError("shared_h2_source_changed")
sys.path.insert(0, str(HERE))
from kaggle_compatibility_replay import (
    EVIDENCE, ENVELOPE, PROBE, STAGES, VERSION, canonical, capability_probe, child_environment,
    file_sha, identity_rows, load_approval as load_pinned_policy, mapped_path, parse,
    probe_runtime, reference_contract, require, sha, stable, validate_stage, verify_stream, write_json,
)

MANIFEST = "candidate-private-package.manifest.json"
REFERENCE = "tokenizer_reference_only"
REPLAY = "candidate_development_replay"
CANDIDATES = {f"{family}_{mode}": mode for family in ("codebert", "graphcodebert")
              for mode in ("message", "code", "combined")}
RUNTIME = {"runtime/" + name for name in
           ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")}
COMMON = {
    "inputs/validation-unlabeled.json", "reviewed/inventory.json",
    "historical/train_codejit_codebert.py", "historical/run_codejit_large_baselines.py",
    "historical/codejit_e12_transformer_replay.py",
    *("code/" + name for name in ("platform_worker.py", "authoritative_prefix.py", "tokenizer_parity.py",
                                  "offline.py", "trusted-evidence.v2.json")),
    *("libphase/app/intelligence/recovery/" + name for name in
      ("__init__.py", "archive.py", "verification.py")),
}
REPLAY_MEMBERS = {"reviewed/semantic.json", "native-reference/reference.json",
                  "code/candidate_diagnostic_worker_v2.py"}


def load_approval(path, fingerprint, folder):
    policy, evidence = load_pinned_policy(path, fingerprint, folder)
    require(policy.get("schema_version") == 2 and policy.get("scope") in {REFERENCE, REPLAY},
            "invalid_candidate_approval_scope")
    return policy, evidence


def policy_template(manifest, archive_sha, manifest_sha):
    return {
        "schema_version": 2, "scope": manifest["scope"], "candidate": manifest["candidate"],
        "mode": manifest["mode"], "model_version": VERSION,
        "archive_sha256": archive_sha, "manifest_sha256": manifest_sha,
        "runtime_sha256": manifest["runtime_sha256"],
        "host_only_pins": manifest["host_only_pins"],
        "orchestration_sha256": file_sha(HERE / Path(__file__).name), "shared_runner_sha256": SHARED_SHA,
        "environment_probe_sha256": file_sha(HERE / PROBE),
        "review_reference": None, "gpu_uuid": None, "environment_sha256": dict.fromkeys(EVIDENCE),
        "resource_envelope": ENVELOPE,
    }


def validate_bindings(policy, manifest):
    candidate, scope = manifest["candidate"], manifest["scope"]
    require(candidate in CANDIDATES and manifest["mode"] == CANDIDATES[candidate]
            and manifest["model_version"] == VERSION and manifest["schema_version"] == 2,
            "candidate_manifest_identity_mismatch")
    runtime = manifest["runtime_sha256"]
    require(set(runtime) == RUNTIME and scope in {REFERENCE, REPLAY}, "invalid_candidate_manifest")
    expected_members = COMMON | RUNTIME
    if scope == REFERENCE:
        expected_members = expected_members - {"runtime/model.safetensors"}
    else:
        expected_members |= REPLAY_MEMBERS
    require(set(manifest["files"]) == expected_members and all(
        manifest["files"][name]["sha256"] == runtime[name] for name in expected_members & RUNTIME
    ), "candidate_manifest_membership_mismatch")
    expected = policy_template(manifest, policy["archive_sha256"], policy["manifest_sha256"])
    for key in ("review_reference", "gpu_uuid", "environment_sha256"):
        expected[key] = policy[key]
    require(canonical(policy) == canonical(expected), "execution_policy_binding_mismatch")


def reference_binding(manifest):
    paths = manifest["files"]
    return {
        "candidate": manifest["candidate"], "mode": manifest["mode"], "model_version": VERSION,
        "runtime_sha256": manifest["runtime_sha256"],
        "inventory_sha256": paths["reviewed/inventory.json"]["sha256"],
        "inputs_sha256": paths["inputs/validation-unlabeled.json"]["sha256"],
        "native_worker_sha256": paths["code/platform_worker.py"]["sha256"],
        "historical_sha256": {name: pin["sha256"] for name, pin in paths.items() if name.startswith("historical/")},
    }


def bound_reference(document, manifest, keys):
    require(set(document) == {"binding", "batches"} and document["binding"] == reference_binding(manifest),
            "cross_candidate_reference_binding")
    reference_contract(document["batches"], keys)
    return document["batches"]


def verify_archive(path, policy, target=None):
    require(file_sha(path) == policy["archive_sha256"], "transport_fingerprint_mismatch")
    with ZipFile(path) as archive:
        members = archive.infolist()
        names = [item.filename for item in members]
        require(len(names) == len(set(names)) <= 24, "unexpected_archive_member_count")
        for item in members:
            name = item.filename
            parts = PurePosixPath(name).parts
            mode = stat.S_IFMT(item.external_attr >> 16)
            require(parts and "/".join(parts) == name and not name.startswith("/")
                    and ".." not in parts and ":" not in name and "\\" not in name
                    and item.orig_filename == name and not item.is_dir() and not (item.external_attr & 0x10)
                    and mode in (0, stat.S_IFREG)
                    and not (item.flag_bits & 1), "unsafe_archive_member")
        require(MANIFEST in names and archive.getinfo(MANIFEST).file_size <= 65536,
                "manifest_size_mismatch")
        raw = archive.read(MANIFEST)
        require(sha(raw) == policy["manifest_sha256"], "manifest_fingerprint_mismatch")
        manifest = parse(raw)
        validate_bindings(policy, manifest)
        pins = manifest["files"]
        require(set(names) == {MANIFEST, *pins} and sum(item.file_size for item in members) == len(raw) + sum(pin["bytes"] for pin in pins.values()),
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


def verify_tree(root, policy):
    raw = (root / MANIFEST).read_bytes()
    require(sha(raw) == policy["manifest_sha256"], "manifest_fingerprint_mismatch")
    manifest = parse(raw)
    validate_bindings(policy, manifest)
    entries = list(root.rglob("*"))
    require(all(not p.is_symlink() and (p.is_file() or p.is_dir()) for p in entries),
            "unsafe_package_entry")
    require({p.relative_to(root).as_posix() for p in entries if p.is_file()}
            == {MANIFEST, *manifest["files"]}, "unexpected_package_file")
    for name, pin in manifest["files"].items():
        with (root / name).open("rb") as stream:
            verify_stream(stream, pin)
    return manifest


def child(root, stage, manifest):
    # Bind only the two worker-local Path constructors at the Docker mount constant.
    sys.path[:0] = [str(root / "code"), str(root / "libphase")]
    import platform_worker
    platform_worker.Path = lambda value: mapped_path(root, value)
    records = parse((root / "inputs/validation-unlabeled.json").read_bytes())
    keys = identity_rows(records)
    inv = parse((root / "reviewed/inventory.json").read_bytes())
    require((inv["candidate"], inv["model_version"], inv["subset"], inv["review_status"])
            == (manifest["candidate"], VERSION, "validation", "approved")
            and inv["artifact_sha256"] == manifest["runtime_sha256"]
            and [(r["repo"], r["commit_id"]) for r in inv["inputs"]] == keys, "reviewed_inventory_mismatch")
    sources = {f"src/{name}": base64.b64encode((root / "historical" / name).read_bytes()).decode("ascii")
               for name in ("train_codejit_codebert.py", "run_codejit_large_baselines.py")}
    if stage == "reference":
        from transformers import AutoTokenizer
        from authoritative_prefix import InputApproval, OperatorInventory
        tokenizer = AutoTokenizer.from_pretrained(str(root / "runtime"), local_files_only=True,
                                                 trust_remote_code=False)
        inventory = OperatorInventory(inv["candidate"], VERSION, tuple(inv["artifact_sha256"].items()),
                                      tuple(InputApproval(**row) for row in inv["inputs"]))
        source = (root / "historical/codejit_e12_transformer_replay.py").read_bytes()
        batches = platform_worker.token_batches(
            {"records": records, "sources": sources, "replay_source": base64.b64encode(source).decode()},
            tokenizer, inventory, True)
        return {"binding": reference_binding(manifest), "batches": batches}

    import candidate_diagnostic_worker_v2 as diagnostic
    diagnostic.Path = platform_worker.Path
    reference = bound_reference(parse((root / "native-reference/reference.json").read_bytes()), manifest, keys)
    reference_sha = reference_contract(reference, keys)
    job = {
        "stage": "replay" if stage in ("historical", "platform") else stage,
        "candidate": manifest["candidate"], "model_version": VERSION,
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


def run(args):
    policy, evidence = load_approval(args.policy, args.policy_sha256, args.evidence)
    require(args.output.parent.resolve() == Path("/kaggle/working"), "output_requires_kaggle_working")
    require(not args.output.exists(), "run_directory_already_exists")
    manifest = verify_archive(args.archive, policy)
    validate_bindings(policy, manifest)
    env = child_environment(policy["gpu_uuid"])
    runtime = probe_runtime(policy, evidence, env)
    args.output.mkdir()
    package = args.output / "private-work"
    hashes = {}
    stage = "package"
    prior = {}
    try:
        verify_archive(args.archive, policy, package)
        verify_tree(package, policy)
        keys = identity_rows(parse((package / "inputs/validation-unlabeled.json").read_bytes()))
        reference_only = policy["scope"] == REFERENCE
        if not reference_only:
            reference = bound_reference(parse((package / "native-reference/reference.json").read_bytes()), manifest, keys)
            reference_sha = reference_contract(reference, keys)
        hashes["environment.json"] = write_json(args.output / "environment.json", runtime)
        for stage in ("reference",) if reference_only else STAGES:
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
            elapsed = time.monotonic() - started
            require(elapsed <= ENVELOPE["timeout_seconds"], "stage_timeout")
            if reference_only:
                bound_reference(payload, manifest, keys)
                hashes["reference.json"] = write_json(args.output / "reference.json", payload)
                payload = {"reference_sha256": hashes["reference.json"], "seconds": elapsed}
            else:
                payload["seconds"] = elapsed
                validate_stage(stage, payload, keys, reference_sha)
            name = "reference-receipt.json" if reference_only else f"{stage}.json"
            hashes[name] = write_json(args.output / name, {
                "stage": stage, "status": "passed", "candidate": manifest["candidate"], "model_version": VERSION,
                "policy_sha256": args.policy_sha256, "prior_receipts": prior,
                "environment_sha256": hashes["environment.json"], "payload": payload,
            })
            prior[stage] = hashes[name]
    except Exception as exc:
        write_json(args.output / "failure.json", {"stage": stage, "status": "failed",
                   "policy_sha256": args.policy_sha256, "completed": hashes, "error": type(exc).__name__,
                   "observations": payload if stage in (*STAGES, "reference") else None})
        raise
    finally:
        if package.exists():
            shutil.rmtree(package)
    print(write_json(args.output / "index.json", {"policy_sha256": args.policy_sha256, "files": hashes}))


def verify_export(root, fingerprint, policy_sha, keys, reference, policy, evidence, manifest):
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
        binding = {"stage": stage, "status": "passed", "candidate": manifest["candidate"], "model_version": VERSION,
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
        manifest = verify_tree(root, policy)
        stages = ("reference",) if policy["scope"] == REFERENCE else STAGES
        require(stage in stages and os.environ.get("CUDA_VISIBLE_DEVICES") == policy["gpu_uuid"],
                "unauthorized_child_binding")
        # Keep historical worker progress messages away from the JSON transport.
        from contextlib import redirect_stdout
        with redirect_stdout(sys.stderr):
            payload = child(root, stage, manifest)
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
