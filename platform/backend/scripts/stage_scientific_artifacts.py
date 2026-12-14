"""Stage pinned scientific artifacts without deserializing or executing them."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.intelligence.recovery.archive import member_name, no_redirect, safe_open
from app.intelligence.recovery.verification import parse_json
from app.intelligence.scientific_registry import FEATURES, PINNED, ROOT, load_scientific_registry, pinned_blob
from scripts.reconcile_scientific_artifacts import digest, validate_zip_member

ARCHIVE_METADATA = {
    "backup_manifest.json",
    "reports/codejit_explainability_v1/code_pilot/summary.json",
    "reports/codejit_explainability_v1/code_pilot/visibility_audit.csv",
    "reports/codejit_train_val_v3/train_manifest.csv",
    "reports/codejit_train_val_v3/val_manifest.csv",
    "reports/codejit_v3_baseline_summary.csv",
    "src/run_codejit_large_baselines.py",
    "src/train_codejit_codebert.py",
}
WINDOWS_DEVICES = {"con", "prn", "aux", "nul"} | {
    f"{prefix}{index}" for prefix in ("com", "lpt") for index in range(1, 10)
}


def external(path):
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("absolute_external_path_required")
    path = no_redirect(path)
    if path.is_relative_to(ROOT) or ROOT.is_relative_to(path):
        raise ValueError("repository_path_forbidden")
    return path


def destination(root, item):
    if (item.category not in {"transformers", "pipelines", "calibration"}
        or any(not re.fullmatch("[a-z0-9][a-z0-9_-]*", value) for value in (item.candidate, item.version))):
        raise ValueError("invalid_artifact_destination")
    paths = {pin.destination for pin in item.files}
    if (not paths or len(paths) != len(item.files)
        or any(not re.fullmatch(r"(runtime|development)/[a-z0-9_]+\.(json|csv|safetensors|joblib)", name)
               or PurePosixPath(name).stem in WINDOWS_DEVICES
               for name in paths)
        or any(type(pin.size) is not int or not 0 < pin.size <= 510 * 1024**2
               or not re.fullmatch("[0-9a-f]{64}", pin.sha256) for pin in item.files)):
        raise ValueError("invalid_artifact_file_pin")
    return no_redirect(external(root) / item.category / item.candidate / item.version)


def copy_verified(source, pin, output=None):
    hashed = hashlib.sha256()
    remaining = pin.size
    while remaining:
        block = source.read(min(remaining, 1024 * 1024))
        if not block:
            raise ValueError("artifact_size_mismatch")
        remaining -= len(block)
        hashed.update(block)
        if output is not None:
            output.write(block)
    if source.read(1):
        raise ValueError("artifact_size_mismatch")
    if hashed.hexdigest() != pin.sha256:
        raise ValueError("artifact_fingerprint_mismatch")


def archive_members(archive, registry):
    expected = {pin.source: pin for item in registry.candidates if item.category == "transformers"
                for pin in item.files}
    allowed = expected.keys() | ARCHIVE_METADATA
    parents = {parent.as_posix() for name in allowed for parent in PurePosixPath(name).parents}
    entries = archive.infolist()
    if len(entries) > 256:
        raise ValueError("archive_entry_limit")
    seen, files = set(), {}
    for entry in entries:
        name = member_name(entry.orig_filename)
        if name.casefold() in seen:
            raise ValueError("duplicate_archive_entry")
        seen.add(name.casefold())
        validate_zip_member(entry, allow_directory=True)
        if entry.is_dir() and entry.file_size:
            raise ValueError("directory_member_has_payload")
        if name not in (parents if entry.is_dir() else allowed):
            raise ValueError("unexpected_archive_member")
        if not entry.is_dir() and name in expected:
            if entry.file_size != expected[name].size:
                raise ValueError("member_size_mismatch")
            files[name] = entry
    if files.keys() != expected.keys():
        raise ValueError("incomplete_authoritative_archive")
    return files


@contextmanager
def verified_archive(path, registry):
    with safe_open(external(path)) as stream:
        if os.fstat(stream.fileno()).st_size != registry.archive_bytes or digest(stream) != registry.archive_sha256:
            raise ValueError("archive_fingerprint_mismatch")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            members = archive_members(archive, registry)
            yield lambda pin: archive.open(members[pin.source])


def validate_calibrator(raw, manifest_sha256):
    value = parse_json(raw)
    fields = {"schema_version", "method", "fit_scope", "commits", "repositories", "feature_count", "source",
              "source_sha256", "validation_manifest_sha256", "feature_source_sha256", "sklearn_version",
              "scaler_mean", "scaler_scale", "coefficients", "intercept", "classes", "threshold",
              "heldout_test_accessed"}
    if (not isinstance(value, dict) or value.keys() != fields or type(value["schema_version"]) is not int
        or value["schema_version"] != 1
        or value["method"] != "window_aware" or value["fit_scope"] != "development_validation_only"
        or value["heldout_test_accessed"] is not False or value["feature_count"] != len(FEATURES)
        or value["validation_manifest_sha256"] != manifest_sha256
        or value["feature_source_sha256"] != "1f56bdd3b64a2e480a15dc3392bee4eda603591f7e588bda7e82f7d48c04d122"
        or (value["commits"], value["repositories"]) != (323, 63)
        or value["classes"] != [0, 1] or any(type(num) is not int for num in value["classes"])
        or value["threshold"] != 0.5
        or not isinstance(value["coefficients"], list) or len(value["coefficients"]) != 1):
        raise ValueError("invalid_calibrator_schema")
    for row, size in ((value["scaler_mean"], 2), (value["scaler_scale"], 2),
                      (value["coefficients"][0], 2), (value["intercept"], 1)):
        if (not isinstance(row, list) or len(row) != size
            or any(type(num) not in (int, float) or not math.isfinite(num) for num in row)):
            raise ValueError("invalid_calibrator_values")
    if any(num <= 0 for num in value["scaler_scale"]):
        raise ValueError("invalid_calibrator_scale")


def receipt(item, archive_hash=None):
    revision, path, expected = PINNED[item.authority]
    return {"schema_version": "1", "candidate": item.candidate, "version": item.version,
            "authority": {"commit": revision, "path": path, "sha256": expected},
            "archive_sha256": archive_hash, "files": [asdict(pin) for pin in item.files]}


def verify_staged(target, item, archive_hash):
    allowed = {pin.destination for pin in item.files} | {"provenance/receipt.json"}
    groups = {name.split("/")[0] for name in allowed}
    if not target.is_dir() or {entry.name for entry in target.iterdir()} != groups:
        raise ValueError("existing_destination_conflict")
    for group in groups:
        folder = no_redirect(target / group)
        if not folder.is_dir() or {f"{group}/{entry.name}" for entry in folder.iterdir()} != {
            name for name in allowed if name.startswith(group + "/")
        }:
            raise ValueError("existing_destination_conflict")
    with safe_open(target / "provenance/receipt.json") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536 or parse_json(raw) != receipt(item, archive_hash):
        raise ValueError("existing_receipt_conflict")
    for pin in item.files:
        with safe_open(target / pin.destination) as stream:
            copy_verified(stream, pin)


def stage(root, item, open_source, archive_hash=None):
    target = destination(root, item)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = target.with_name(target.name + ".lock")
    with lock.open("x"):
        pass
    try:
        if target.exists():
            verify_staged(target, item, archive_hash)
            return "already_verified"
        if shutil.disk_usage(target.parent).free < sum(pin.size for pin in item.files) + 65536:
            raise ValueError("insufficient_space")
        pending = Path(tempfile.mkdtemp(prefix=".staging-", dir=target.parent))
        try:
            for pin in item.files:
                output = pending / pin.destination
                output.parent.mkdir(exist_ok=True)
                with open_source(pin) as source, output.open("xb") as stream:
                    copy_verified(source, pin, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
            provenance = pending / "provenance"
            provenance.mkdir()
            with (provenance / "receipt.json").open("x", encoding="utf-8") as stream:
                json.dump(receipt(item, archive_hash), stream, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            if target.exists():
                raise ValueError("existing_destination_conflict")
            pending.rename(target)
        finally:
            if pending.exists():
                cleanup = no_redirect(pending)
                if cleanup.parent != target.parent or not cleanup.name.startswith(".staging-"):
                    raise ValueError("unsafe_staging_cleanup")
                shutil.rmtree(cleanup)
        return "staged_verified"
    finally:
        lock.unlink()


def status(root, item, registry):
    try:
        target = destination(root, item)
        available = "staged" if target.exists() else "missing"
        if available == "staged":
            verify_staged(target, item, registry.archive_sha256 if item.category == "transformers" else None)
        integrity = "verified" if available == "staged" else "unverified"
    except (OSError, ValueError):
        available, integrity = "unavailable", "rejected"
    return {**asdict(item), "source_provenance": receipt(item)["authority"],
            "availability": available, "artifact_integrity": integrity,
            "runtime_compatibility": "unverified", "development_replay": "unverified",
            "platform_approval": "disabled"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("calibrator")
    transformer = commands.add_parser("transformers")
    transformer.add_argument("--archive", type=Path, required=True)
    transformer.add_argument("--candidate", action="append", required=True)
    baseline = commands.add_parser("baseline")
    baseline.add_argument("--candidate", required=True)
    baseline.add_argument("--source", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        root = external(args.root)
        registry = load_scientific_registry()
        if args.command == "status":
            result = {"candidates": [status(root, item, registry) for item in registry.candidates],
                      "profiles": registry.profiles(), "development": registry.development}
        elif args.command == "transformers":
            items = [registry.find(name) for name in dict.fromkeys(args.candidate)]
            if any(item.category != "transformers" for item in items):
                raise ValueError("invalid_transformer_candidate")
            with verified_archive(args.archive, registry) as source:
                result = {item.candidate: stage(root, item, source, registry.archive_sha256) for item in items}
        elif args.command == "baseline":
            item = registry.find(args.candidate)
            source = external(args.source)
            if item.category != "pipelines" or source.name != item.files[0].source:
                raise ValueError("unexpected_baseline_source")
            if not source.exists():
                print(json.dumps({item.candidate: "missing"}))
                return 2
            result = {item.candidate: stage(root, item, lambda _: safe_open(source))}
        else:
            item = registry.find("window_aware")
            raw = pinned_blob("calibration")
            validate_calibrator(raw, registry.development["validation_manifest_sha256"])
            result = {item.candidate: stage(root, item, lambda _: io.BytesIO(raw))}
    except FileNotFoundError:
        print(json.dumps({"status": "missing_source_or_artifact"}))
        return 2
    except (ValueError, OSError, zipfile.BadZipFile, RuntimeError):
        print(json.dumps({"status": "rejected_or_failed"}))
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
