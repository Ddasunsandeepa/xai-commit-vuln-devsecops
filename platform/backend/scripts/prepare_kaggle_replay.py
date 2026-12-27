"""Materialize the reviewed private development package, or compare exported scores."""
import argparse
import base64
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_STORED, ZipFile

from investigate_prefix_numerics import BASE_SOURCE, PINS, comparison, l, load_evidence

sys.path.insert(0, str(l.RUNTIME))
import kaggle_compatibility_replay as replay


def materialize(args):
    raw = l.read_pinned(args.manifest, replay.MANIFEST_SHA, 4196)
    manifest = replay.parse(raw)
    if l.source_digest() != BASE_SOURCE:
        raise ValueError("authoritative_source_changed")
    run = l.external(args.run_root)
    l.read_pinned(run / "receipts/replay.json", PINS["receipts/replay.json"], 32 * 1024**2)
    registry = l.load_scientific_registry()
    item = registry.find(replay.CANDIDATE)
    validation = l.frozen_allocations(registry)["validation"]
    inventory = l.load_operator_inventory(
        l.read_pinned(run / "reviewed/inventory.json", PINS["reviewed/inventory.json"], 1024**2),
        trusted_sha256=PINS["reviewed/inventory.json"], record=item, canonical_identities=sorted(validation),
    )
    l.validate_semantic(l.read_pinned(run / "reviewed/semantic.json", PINS["reviewed/semantic.json"], 65536),
                        inventory)
    artifact = l.destination(l.external(args.root), item)
    runtime = l.verify_runtime_mount(artifact / "runtime", inventory)
    sources = {Path(name).name: base64.b64decode(value, validate=True)
               for name, value in l.historical_sources().items()}
    sources["codejit_e12_transformer_replay.py"] = subprocess.check_output(
        ["git", "show", f"{l.PINNED['transformers'][0]}:src/codejit_e12_transformer_replay.py"], cwd=l.ROOT)
    inputs = replay.canonical(l.input_records(validation, inventory))
    origins = {
        **{f"runtime/{name}": runtime / name for name, _ in inventory.runtime_sha256},
        **{key: run / key for key in ("reviewed/inventory.json", "reviewed/semantic.json",
                                     "native-reference/reference.json")},
        "inputs/validation-unlabeled.json": inputs,
        **{f"historical/{name}": source for name, source in sources.items()},
        **{f"code/{name}": l.RUNTIME / name for name in ("authoritative_prefix.py", "offline.py",
          "tokenizer_parity.py", "trusted-evidence.v2.json", "numerical_diagnostic_worker.py")},
        "code/platform_worker.py": l.RUNTIME / "native_prefix_worker.py",
        **{f"libphase/app/intelligence/recovery/{name}": l.BACKEND / "app/intelligence/recovery" / name
           for name in ("__init__.py", "archive.py", "verification.py")},
    }
    if origins.keys() != manifest["files"].keys():
        raise ValueError("unexpected_materialization_inventory")
    for name, source in origins.items():
        pin = manifest["files"][name]
        if isinstance(source, Path):
            with l.safe_open(source) as stream:
                replay.verify_stream(stream, pin)
        elif len(source) != pin["bytes"] or replay.sha(source) != pin["sha256"]:
            raise ValueError(f"source_fingerprint_mismatch: {name}")
    output = l.external(args.output)
    output.mkdir()
    staging = output / "payload"
    staging.mkdir()
    (staging / replay.MANIFEST).write_bytes(raw)
    for name, source in origins.items():
        target = staging / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            if isinstance(source, bytes):
                stream.write(source)
            else:
                with l.safe_open(source) as incoming:
                    shutil.copyfileobj(incoming, stream, 1024**2)
    replay.verify_tree(staging)
    archive = output / "graphcodebert-code-private-package.zip"
    with ZipFile(archive, "x", compression=ZIP_STORED) as zipped:
        for name in (replay.MANIFEST, *sorted(origins)):
            zipped.write(staging / name, arcname=name)
    archive_sha = replay.file_sha(archive)
    replay.verify_archive(archive, archive_sha)
    report = {"archive": archive.name, "bytes": archive.stat().st_size, "sha256": archive_sha,
              "manifest_sha256": replay.MANIFEST_SHA, "payload_bytes": manifest["payload_bytes"],
              "uncompressed_bytes": 517555410,
              "members": {replay.MANIFEST: {"bytes": len(raw), "sha256": replay.MANIFEST_SHA},
                          **manifest["files"]}}
    (output / "archive-verification.json").write_bytes(replay.canonical(report))
    policy = replay.policy_template(manifest, archive_sha)
    (output / "execution-policy.draft.json").write_bytes(replay.canonical(policy))
    print(json.dumps(report, indent=2))


def compare(args):
    policy, evidence = replay.load_approval(args.policy, args.policy_sha256, args.evidence)
    manifest = replay.verify_archive(args.archive, policy["archive_sha256"])
    replay.validate_bindings(policy, manifest)
    _, _, keys, _, expected, transcript, _, _, _, _ = load_evidence(args)
    results = replay.verify_export(args.results, args.index_sha256, args.policy_sha256, keys, transcript, policy,
                                   evidence)
    historical, platform = (l.ordered_probabilities(results[name]["predictions"], keys)
                            for name in ("historical", "platform"))
    report = {"historical_vs_platform": comparison(historical, platform),
              "historical_vs_frozen": comparison(historical, expected),
              "platform_vs_frozen": comparison(platform, expected)}
    passed = all(not data["outside_tolerance"] and not data["classification_disagreements"]
                 for data in report.values())
    print(json.dumps({"compatibility_passed": passed, **report}, indent=2))
    return 0 if passed else 1


def draft(args):
    manifest = replay.verify_archive(args.archive, args.archive_sha256)
    print(replay.write_json(args.output, replay.policy_template(manifest, args.archive_sha256)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("materialize")
    host = commands.add_parser("compare")
    refresh = commands.add_parser("draft")
    for command in (stage, host):
        for option in ("root", "run-root"):
            command.add_argument("--" + option, required=True, type=Path)
    for option in ("manifest", "output"):
        stage.add_argument("--" + option, required=True, type=Path)
    for option in ("archive", "policy", "evidence", "results"):
        host.add_argument("--" + option, required=True, type=Path)
    for option in ("policy-sha256", "index-sha256"):
        host.add_argument("--" + option, required=True)
    for option in ("archive", "output"):
        refresh.add_argument("--" + option, required=True, type=Path)
    refresh.add_argument("--archive-sha256", required=True)
    args = parser.parse_args()
    return {"materialize": materialize, "compare": compare, "draft": draft}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
