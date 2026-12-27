"""Prepare candidate-bound private transports and compare development replay on the host."""
import argparse
import base64
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_STORED, ZipFile

from investigate_prefix_numerics import BASE_SOURCE, PINS, comparison, l

sys.path.insert(0, str(l.RUNTIME))
import kaggle_candidate_replay_v2 as replay


def authority(root, candidate):
    item = l.load_scientific_registry().find(candidate)
    if item.candidate not in replay.CANDIDATES or item.version != replay.VERSION or item.category != "transformers":
        raise ValueError("unknown_authoritative_candidate")
    artifact = l.destination(l.external(root), item)
    runtime = {pin.destination: pin.sha256 for pin in item.files if pin.destination in replay.RUNTIME}
    prediction, = (pin for pin in item.files if pin.destination == "development/validation_predictions.csv")
    return item, artifact, runtime, prediction


def historical():
    sources = {f"historical/{Path(name).name}": base64.b64decode(value, validate=True)
               for name, value in l.historical_sources().items()}
    raw = subprocess.check_output(
        ["git", "show", f"{l.PINNED['transformers'][0]}:src/codejit_e12_transformer_replay.py"], cwd=l.ROOT)
    if l.sha(raw) != l.REPLAY_SHA:
        raise ValueError("historical_replay_source_mismatch")
    sources["historical/codejit_e12_transformer_replay.py"] = raw
    return sources


def frozen(artifact, prediction, validation):
    with l.safe_open(artifact / prediction.destination) as stream:
        raw = stream.read(prediction.size + 1)
    l.verify_predictions(raw, prediction, validation)
    return [float(row["probability_positive"]) for row in l.rows(raw, {"probability_positive"})]


def source_pins():
    attestation = l.parse_json((l.RUNTIME / "label-attestation.v1.json").read_bytes())
    for name, pin in attestation["source_sha256"].items():
        raw = subprocess.check_output(["git", "show", f"{attestation['evidence_commit']}:{name}"], cwd=l.ROOT)
        if l.sha(raw) != pin:
            raise ValueError("semantic_historical_source_mismatch")
    return attestation["source_sha256"]


def reviewed_reference(args, manifest, keys):
    policy, evidence = replay.load_approval(args.reference_policy, args.reference_policy_sha256, args.evidence)
    index, files = read_export(args.reference_results, args.reference_index_sha256, args.reference_policy_sha256,
                               {"environment.json", "reference.json", "reference-receipt.json"})
    reference_manifest = replay.verify_archive(args.reference_archive, policy)
    if (policy["scope"] != replay.REFERENCE or policy["candidate"] != manifest["candidate"]
        or replay.reference_binding(reference_manifest) != replay.reference_binding(manifest)):
        raise ValueError("cross_candidate_reference_policy")
    verify_environment(files["environment.json"], policy, evidence)
    receipt = files["reference-receipt.json"]
    expected = {
        "stage": "reference", "status": "passed", "candidate": manifest["candidate"],
        "model_version": replay.VERSION, "policy_sha256": args.reference_policy_sha256,
        "prior_receipts": {}, "environment_sha256": index["files"]["environment.json"],
        "payload": {"reference_sha256": index["files"]["reference.json"],
                    "seconds": receipt["payload"]["seconds"]},
    }
    if receipt != expected or not 0 <= receipt["payload"]["seconds"] <= replay.ENVELOPE["timeout_seconds"]:
        raise ValueError("invalid_reference_receipt")
    replay.bound_reference(files["reference.json"], manifest, keys)
    return (args.reference_results / "reference.json").read_bytes()


def read_export(root, index_hash, policy_hash, expected_names):
    index = replay.parse(l.read_pinned(root / "index.json", index_hash, 65536))
    if index["policy_sha256"] != policy_hash or set(index["files"]) != expected_names:
        raise ValueError("candidate_export_index_mismatch")
    return index, {name: replay.parse(l.read_pinned(root / name, pin, 32 * 1024**2))
                   for name, pin in index["files"].items()}


def verify_environment(actual, policy, evidence):
    if (actual["driver"][0] != policy["gpu_uuid"] or actual["driver"][2] != "580.178.04"
        or actual["device"]["name"] != "Tesla T4" or actual["device"]["compute_capability"] != [7, 5]
        or actual["stable"] != replay.stable(evidence["K2.json"]) or actual["capability"] != evidence["K3.json"]):
        raise ValueError("candidate_reference_environment_mismatch")


def file_pin(origin):
    if isinstance(origin, bytes):
        return {"bytes": len(origin), "sha256": replay.sha(origin)}
    return {"bytes": origin.stat().st_size, "sha256": replay.file_sha(origin)}


def prepare(args):
    if l.source_digest() != BASE_SOURCE:
        raise ValueError("pinned_platform_source_changed")
    item, artifact, runtime, prediction = authority(args.root, args.candidate)
    registry = l.load_scientific_registry()
    validation = l.frozen_allocations(registry)["validation"]
    keys = sorted(validation)
    origin = l.read_pinned(args.shared_inventory, PINS["reviewed/inventory.json"], 1024**2)
    # The original operator references attest these exact extraction rows. The new
    # candidate and runtime binding is submitted for review via the new policy.
    payload = l.parse_json(origin)
    payload.update(candidate=item.candidate, model_version=item.version, artifact_sha256=runtime)
    inventory_raw = replay.canonical(payload)
    inventory = l.load_operator_inventory(inventory_raw, trusted_sha256=l.sha(inventory_raw),
                                           record=item, canonical_identities=keys)
    frozen(artifact, prediction, validation)
    originals = {
        "inputs/validation-unlabeled.json": replay.canonical(l.input_records(validation, inventory)),
        "reviewed/inventory.json": inventory_raw,
        **historical(),
        **{f"code/{name}": l.RUNTIME / name for name in
           ("authoritative_prefix.py", "tokenizer_parity.py", "offline.py", "trusted-evidence.v2.json")},
        "code/platform_worker.py": l.RUNTIME / "native_prefix_worker.py",
        **{f"libphase/app/intelligence/recovery/{name}": l.BACKEND / "app/intelligence/recovery" / name
           for name in ("__init__.py", "archive.py", "verification.py")},
    }
    full = args.command == "prepare-replay"
    runtime_pins = {pin.destination: pin for pin in item.files if pin.destination in replay.RUNTIME}
    for name, pin in runtime_pins.items():
        with l.safe_open(artifact / name) as stream:
            replay.verify_stream(stream, {"bytes": pin.size, "sha256": pin.sha256})
        if full or name != "runtime/model.safetensors":
            originals[name] = artifact / name

    semantic_evidence = {
        "candidate": item.candidate, "mode": item.input_mode, "model_version": item.version,
        "runtime_sha256": runtime, "historical_source_sha256": source_pins(),
        "frozen_predictions_sha256": prediction.sha256, "rows": len(keys),
        "repositories": len({repo for repo, _ in keys}),
    }
    semantic = {
        "candidate": item.candidate, "model_version": item.version, "runtime_sha256": dict(inventory.runtime_sha256),
        "dataset_labels": {"0": "research_negative_label", "1": "research_positive_label"},
        "positive_column": 1, "historical_threshold": 0.5, "review_reference": None,
        "evidence_sha256": replay.sha(replay.canonical(semantic_evidence)),
    }
    manifest = {"schema_version": 2, "scope": replay.REPLAY if full else replay.REFERENCE,
                "candidate": item.candidate, "mode": replay.CANDIDATES[item.candidate],
                "model_version": item.version, "runtime_sha256": runtime,
                "host_only_pins": {"frozen_validation_predictions_sha256": prediction.sha256,
                                   "semantic_evidence_sha256": semantic["evidence_sha256"]},
                "files": {name: file_pin(origin) for name, origin in originals.items()}}
    if full:
        raw = l.read_pinned(args.semantic, args.semantic_sha256, 65536)
        l.validate_semantic(raw, inventory)
        observed = replay.parse(raw)
        if observed != {**semantic, "review_reference": observed["review_reference"]}:
            raise ValueError("semantic_evidence_binding_mismatch")
        originals.update({"reviewed/semantic.json": raw,
                          "native-reference/reference.json": reviewed_reference(args, manifest, keys),
                          "code/candidate_diagnostic_worker_v2.py": l.RUNTIME / "candidate_diagnostic_worker_v2.py"})
        manifest["files"] = {name: file_pin(origin) for name, origin in originals.items()}
        manifest["host_only_pins"]["reviewed_reference_index_sha256"] = args.reference_index_sha256

    h2, _ = replay.load_pinned_policy(args.environment_policy, args.environment_policy_sha256, args.evidence)
    output = l.external(args.output)
    output.mkdir()
    manifest_sha = replay.write_json(output / replay.MANIFEST, manifest)
    archive = output / f"{item.candidate}-{manifest['scope']}.zip"
    with ZipFile(archive, "x", compression=ZIP_STORED) as zipped:
        zipped.write(output / replay.MANIFEST, replay.MANIFEST)
        for name, origin in sorted(originals.items()):
            if isinstance(origin, bytes):
                zipped.writestr(name, origin)
            else:
                with l.safe_open(origin) as incoming, zipped.open(name, "w") as outgoing:
                    shutil.copyfileobj(incoming, outgoing, 1024**2)
    policy = replay.policy_template(manifest, replay.file_sha(archive), manifest_sha)
    policy.update(gpu_uuid=h2["gpu_uuid"], environment_sha256=h2["environment_sha256"],
                  review_reference=f"{item.candidate} {manifest['scope']} operator review by exact policy digest")
    replay.verify_archive(archive, policy)
    policy_sha = replay.write_json(output / "execution-policy.final-for-approval.json", policy)
    replay.write_json(output / "semantic-review-evidence.json", semantic_evidence)
    replay.write_json(output / "semantic.draft.json", semantic)
    print(json.dumps({"archive": str(archive), "bytes": archive.stat().st_size,
                      "archive_sha256": policy["archive_sha256"], "manifest_sha256": manifest_sha,
                      "policy_sha256": policy_sha, "semantic_evidence_sha256": semantic["evidence_sha256"]}, indent=2))


def compare(args):
    policy, evidence = replay.load_approval(args.policy, args.policy_sha256, args.evidence)
    if policy["scope"] != replay.REPLAY:
        raise ValueError("replay_approval_required")
    item, artifact, runtime, prediction = authority(args.root, policy["candidate"])
    manifest = replay.verify_archive(args.archive, policy)
    if (manifest["runtime_sha256"] != runtime
        or policy["host_only_pins"]["frozen_validation_predictions_sha256"] != prediction.sha256):
        raise ValueError("authoritative_replay_binding_mismatch")
    validation = l.frozen_allocations(l.load_scientific_registry())["validation"]
    keys = sorted(validation)
    with ZipFile(args.archive) as archive:
        reference = replay.bound_reference(replay.parse(archive.read("native-reference/reference.json")), manifest, keys)
    results = replay.verify_export(args.results, args.index_sha256, args.policy_sha256, keys, reference,
                                   policy, evidence, manifest)
    expected = frozen(artifact, prediction, validation)
    historical_scores, platform = [l.ordered_probabilities(results[name]["predictions"], keys)
                                   for name in ("historical", "platform")]
    comparisons = {"historical_vs_platform": comparison(historical_scores, platform),
                   "historical_vs_frozen": comparison(historical_scores, expected),
                   "platform_vs_frozen": comparison(platform, expected)}
    passed = all(not (item["outside_tolerance"] or item["classification_disagreements"])
                 for item in comparisons.values())
    print(json.dumps({"candidate": policy["candidate"], "compatibility_passed": passed, **comparisons}, indent=2))
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare-reference", "prepare-replay", "compare"):
        command = commands.add_parser(name)
        for option in ("root", "evidence"):
            command.add_argument("--" + option, type=Path, required=True)
        if name == "compare":
            for option in ("archive", "policy", "results"):
                command.add_argument("--" + option, type=Path, required=True)
            for option in ("policy-sha256", "index-sha256"):
                command.add_argument("--" + option, required=True)
            continue
        command.add_argument("--candidate", choices=replay.CANDIDATES, required=True)
        for option in ("output", "shared-inventory", "environment-policy"):
            command.add_argument("--" + option, type=Path, required=True)
        command.add_argument("--environment-policy-sha256", required=True)
        if name == "prepare-replay":
            for option in ("semantic", "reference-policy", "reference-results", "reference-archive"):
                command.add_argument("--" + option, type=Path, required=True)
            for option in ("semantic-sha256", "reference-policy-sha256", "reference-index-sha256"):
                command.add_argument("--" + option, required=True)
    args = parser.parse_args()
    return compare(args) if args.command == "compare" else prepare(args)


if __name__ == "__main__":
    raise SystemExit(main())
