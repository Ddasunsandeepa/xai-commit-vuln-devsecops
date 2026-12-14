"""Read-only Phase 4B.3.1 reconciliation; no model loading or dataset evaluation.

Only fixed metadata, allowlisted development artifacts and explicitly supplied
checkpoint archives are read. JSON output is stdout or an exclusively new file.
Archive members are hashed in place, never extracted or deserialized.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[3]
ORIGINAL = "reports/codejit_e12c_original_checkpoint_verification/20261213T084446409150Z"
BASELINES = "reports/codejit_e12c_matched_baselines/20261213T091123337599Z"
CALIBRATOR = "reports/codejit_e12c_final_calibrator/20261213T085729933889Z/calibrator_parameters.json"
PREPARATION = "reports/codejit_e12_final_preparation/20261213T092746318016Z"
DEVELOPMENT = "reports/codejit_e12_unified_development_replay/20261213T092836339616Z"
REGISTRY = f"{ORIGINAL}/authoritative_checkpoint_registry.json"
FROZEN = "reports/codejit_e12_frozen_protocol/protocol.json"
SOURCES = (
    "src/train_codejit_codebert.py", "src/train_codejit_graphcodebert.py",
    "src/run_codejit_large_baselines.py", "src/codejit_e12_transformer_replay.py",
    "src/codejit_e12_baselines.py", "src/codejit_e12_window_runner.py",
    "src/codejit_e12_structural_inference.py", "src/codejit_e12_unified_runner.py",
    "src/codejit_greedy_window_selection.py", "src/codejit_random_window_selection.py",
    "src/analyze_codejit_e11c1_changed_line_coverage.py",
    "src/analyze_codejit_e11c2_uniform_selection.py",
    "src/analyze_codejit_e11b2_fullpatch.py", "src/analyze_codejit_e11d3_reliability.py",
    "src/codejit_e12_extraction_contract.py", "src/codejit_e12_final_execution.py",
)
METADATA = (
    REGISTRY, f"{ORIGINAL}/original_checkpoint_provenance.json",
    f"{ORIGINAL}/artifact_inventory.json", f"{DEVELOPMENT}/artifact_inventory.json",
    f"{ORIGINAL}/recovery_package_evidence.json", f"{ORIGINAL}/environment.json",
    f"{BASELINES}/baseline_registry.json", CALIBRATOR,
    FROZEN, "reports/codejit_e12_frozen_protocol/model_inventory.json",
    f"{PREPARATION}/runtime.json", f"{PREPARATION}/dependency_inventory.json",
    f"{PREPARATION}/development_verification_protocol.json",
    f"{PREPARATION}/final_verification_inventory.json",
    f"{DEVELOPMENT}/verification.json",
    "reports/codejit_e12c_structural_replay/20261213T091153991725Z/verification.json",
    "reports/codejit_e12c_verification/verification.json",
    "platform/inference-runtime/trusted-evidence.v2.json",
    "platform/inference-runtime/label-attestation.v1.json",
    "platform/inference-runtime/requirements.cpu.proposed.txt",
    "platform/backend/app/intelligence/registry.v1.json",
)
BUNDLE_PATTERN = re.compile(
    r"reports/codejit_(?:codebert|graphcodebert)_v3/(message|code|combined)/\1/"
    r"(?:best_model/(?:config\.json|model\.safetensors|tokenizer\.json|tokenizer_config\.json)"
    r"|results\.json|validation_predictions\.csv)\Z"
)
DEVELOPMENT_FILES = {
    "reports/codejit_train_val_v3/train_manifest.csv",
    "reports/codejit_train_val_v3/val_manifest.csv",
    f"{DEVELOPMENT}/validation_predictions.csv",
    f"{DEVELOPMENT}/prediction_parity.csv",
    f"{BASELINES}/validation_predictions.csv",
    "reports/codejit_e11d3_reliability/calibration_cohort.csv",
}


def digest(stream):
    value = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        value.update(block)
    return value.hexdigest()


def normalized_relative(relative):
    if not isinstance(relative, str) or not relative:
        return False
    p = PurePosixPath(relative)
    if (p.is_absolute() or "\\" in relative or ":" in relative
            or "\x00" in relative or any(x in {"", ".", ".."} for x in relative.split("/"))):
        return False
    return True


def allowed(relative):
    """Fail closed before file access, even if an upstream registry is edited."""
    if not normalized_relative(relative):
        return False
    if relative in SOURCES or relative in METADATA or relative in DEVELOPMENT_FILES:
        return True
    if BUNDLE_PATTERN.fullmatch(relative):
        return True
    return relative in {f"{BASELINES}/tfidf_lr_{mode}.joblib" for mode in ("message", "code", "combined")}


def merge_pins(pins, items):
    """Reject contradictory evidence, including duplicates within one inventory."""
    merged = dict(pins)
    for item in items:
        relative, expected = item["path"], item["sha256"]
        if not normalized_relative(relative) or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("Invalid expected fingerprint record")
        if relative in merged and merged[relative] != expected:
            raise ValueError(f"Conflicting expected fingerprints: {relative}")
        merged[relative] = expected
    pins.update(merged)


def validate_registry_paths(authoritative, baseline, pins):
    """Preflight every derived path before stat/open of any artifact target."""
    pending = []
    for candidate in authoritative["candidates"]:
        match = re.fullmatch(r"(codebert|graphcodebert)_(message|code|combined)", candidate["candidate"])
        if not match:
            raise ValueError("Invalid transformer candidate")
        family, mode = match.groups()
        prefix = f"reports/codejit_{family}_v3/{mode}/{mode}/"
        member = candidate["original_archive_member"]
        if not allowed(member) or member != prefix + "best_model/model.safetensors":
            raise ValueError("Invalid original archive member")
        for item in candidate["bundle_files"]:
            relative = item["relative_path"]
            if not allowed(relative) or not BUNDLE_PATTERN.fullmatch(relative) or not relative.startswith(prefix):
                raise ValueError("Invalid checkpoint bundle path")
            pending.append({"path": relative, "sha256": item["sha256"]})
    for item in baseline["models"]:
        if item["candidate"] not in {f"tfidf_lr_{mode}" for mode in ("message", "code", "combined")}:
            raise ValueError("Invalid baseline candidate")
        if item["filename"] != item["candidate"] + ".joblib":
            raise ValueError("Invalid baseline filename")
        relative = f'{BASELINES}/{item["filename"]}'
        if not allowed(relative):
            raise ValueError("Invalid baseline path")
        pending.append({"path": relative, "sha256": item["sha256"]})
    merge_pins(pins, pending)


def archive_reference(path):
    """Portable identity for a reviewed archive; do not publish its host path."""
    return {"filename": Path(path).name, "location": "operator_supplied_external_archive"}


def validate_zip_member(info, *, allow_directory=False):
    mode = (info.external_attr >> 16) & 0xFFFF
    kind = stat.S_IFMT(mode)
    # Mode-less regular entries from DOS/Windows ZIP writers are supported.
    directory = info.is_dir()
    kinds = (0, stat.S_IFREG, stat.S_IFDIR) if allow_directory and directory else (0, stat.S_IFREG)
    if ((directory and not allow_directory) or kind not in kinds
            or info.external_attr & (0x40 | 0x400)
            or (info.external_attr & 0x10 and not directory) or info.file_size > 510 * 1024**2
            or info.flag_bits & 1):
        raise ValueError("Unsupported archive member")


def local_path(relative, root=ROOT):
    if not allowed(relative):
        raise ValueError("Artifact path outside reconciliation allowlist")
    root = root.resolve()
    target = root / relative
    current = root
    for part in PurePosixPath(relative).parts:
        current = current / part
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError("Redirected artifact path")
    if not target.resolve().is_relative_to(root):
        raise ValueError("Artifact escaped repository")
    return target


def git(*args, root=ROOT):
    return subprocess.check_output(["git", *args], cwd=root, text=True, encoding="utf-8").strip()


def record(relative, *, logical_id, expected=None, evidence=None,
           compatibility=None, root=ROOT):
    target = local_path(relative, root)
    present = target.is_file()
    actual = None
    if present:
        with target.open("rb") as stream:
            actual = digest(stream)
    revision = git("log", "-1", "--format=%H", "--", relative, root=root) or None
    blob_hash = None
    if revision:
        blob = subprocess.check_output(["git", "show", f"HEAD:{relative}"], cwd=root)
        blob_hash = hashlib.sha256(blob).hexdigest()
    crlf_only = None
    if present and expected and actual != expected and target.suffix in {".py", ".json", ".csv"}:
        # Diagnostic comparison only; source bytes and acceptance status are unchanged.
        raw = target.read_bytes()
        crlf_only = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == expected
    return {
        "logical_id": logical_id, "repository_path": relative,
        "source_revision": revision, "expected_sha256": expected,
        "actual_sha256": actual, "bytes": target.stat().st_size if present else None,
        "availability": "present" if present else "missing_at_recorded_repository_path",
        "verification_status": ("match" if actual == expected else "mismatch")
        if present and expected else ("fingerprinted_no_expected_hash" if present else "not_verifiable_locally"),
        "evidence_path": evidence, "compatibility_requirements": compatibility or [],
        "head_git_blob_sha256": blob_hash,
        "head_git_blob_matches_expected": blob_hash == expected if blob_hash and expected else None,
        "crlf_to_lf_diagnostic_matches_expected": crlf_only,
        "missing_dependencies": [], "archive_copies": [],
    }


def archive_records(path, expected_hash, entries):
    """A matching archive digest is required before any member is opened."""
    path = Path(path).absolute()
    current = path
    while current != current.parent:
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError("Redirected archive path")
        current = current.parent
    if not path.is_file():
        return {**archive_reference(path), "availability": "missing", "expected_sha256": expected_hash}, {}
    with path.open("rb") as stream:
        actual = digest(stream)
        report = {**archive_reference(path), "bytes": path.stat().st_size,
                  "expected_sha256": expected_hash, "actual_sha256": actual,
                  "verification_status": "match" if actual == expected_hash else "mismatch"}
        if actual != expected_hash:
            return report, {}
        stream.seek(0)
        copies = {}
        with zipfile.ZipFile(stream) as archive:
            for info in archive.infolist():
                validate_zip_member(info, allow_directory=True)
            counts = Counter(archive.namelist())
            for entry in entries:
                name = entry["repository_path"]
                if not allowed(name) or not BUNDLE_PATTERN.fullmatch(name):
                    raise ValueError("Non-bundle archive member denied")
                if counts[name] != 1:
                    copies[name] = {"member": name, "verification_status": "missing_or_duplicate"}
                    continue
                info = archive.getinfo(name)
                validate_zip_member(info)
                with archive.open(info) as member:
                    member_hash = digest(member)
                copies[name] = {"archive_filename": path.name, "member": name,
                                "bytes": info.file_size, "actual_sha256": member_hash,
                                "verification_status": "match" if member_hash == entry["expected_sha256"] else "mismatch"}
        return report, copies


def reconcile(root=ROOT, original_archive=None, recovery_archive=None):
    def read(relative):
        return json.loads(local_path(relative, root).read_text(encoding="utf-8-sig"))
    authoritative = read(REGISTRY)
    baseline = read(f"{BASELINES}/baseline_registry.json")
    protocol = read(FROZEN)
    inventory = read(f"{PREPARATION}/final_verification_inventory.json")
    pins = {}
    merge_pins(pins, inventory)
    for metadata_inventory in (
        f"{ORIGINAL}/artifact_inventory.json", f"{DEVELOPMENT}/artifact_inventory.json"
    ):
        # Only the fixed metadata indexes are read; their targets are never followed.
        data = read(metadata_inventory)
        merge_pins(pins, data)
    validate_registry_paths(authoritative, baseline, pins)
    entries = []
    for candidate in authoritative["candidates"]:
        for item in candidate["bundle_files"]:
            relative = item["relative_path"]
            if not BUNDLE_PATTERN.fullmatch(relative):
                raise ValueError("Invalid checkpoint bundle path")
            entry = record(relative, logical_id=f'{candidate["candidate"]}:{Path(relative).name}',
                           expected=item["sha256"], evidence=REGISTRY, root=root,
                           compatibility=["original six-checkpoint registry", "historical FP16 batch 4 for prefix replay",
                                          "native local tokenizer", "class index 1; research labels only"])
            entry["candidate"] = candidate["candidate"]
            entry["provenance_revision"] = git("log", "-1", "--format=%H", "--", REGISTRY, root=root)
            if not local_path(candidate["original_archive_member"], root).is_file():
                entry["missing_dependencies"] = ["unstaged authoritative weight file"]
            entries.append(entry)
    baseline_location_note = "Registry supplies a filename, not an authoritative deployment directory; checked registry-adjacent path only."
    for item in baseline["models"]:
        relative = f'{BASELINES}/{item["filename"]}'
        entry = record(relative, logical_id=item["candidate"], expected=item["sha256"],
                       evidence=f"{BASELINES}/baseline_registry.json", root=root,
                       compatibility=["scikit-learn 1.6.1 Pipeline: fitted TF-IDF + logistic regression",
                                      "trusted joblib only; no deserialization in reconciliation",
                                      "upstream 32768-byte patch prefix; exact MESSAGE/CODE combined format"])
        entry["location_note"] = baseline_location_note
        entry["missing_dependencies"] = ["approved fitted pipeline bytes", "reviewed isolated dependency lock"]
        entries.append(entry)
    for relative in (*SOURCES, *METADATA, *sorted(DEVELOPMENT_FILES)):
        entries.append(record(relative, logical_id=relative, expected=pins.get(relative),
                              evidence=f"{PREPARATION}/final_verification_inventory.json" if relative in pins else None,
                              compatibility=["bytes only; no model imports or dataset row parsing"], root=root))
    archives = []
    if original_archive:
        report, copies = archive_records(original_archive, authoritative["source_archive_sha256"],
                                         [e for e in entries if e.get("candidate")])
        archives.append(report)
        for entry in entries:
            if entry["repository_path"] in copies:
                entry["archive_copies"].append(copies[entry["repository_path"]])
    if recovery_archive:
        recovery = read(f"{ORIGINAL}/recovery_package_evidence.json")
        report, _ = archive_records(recovery_archive, recovery["package_sha256"], [])
        report["member_verification"] = "not_repeated; original archive bundle used for member identity"
        archives.append(report)
    packages = {}
    for name in ("torch", "transformers", "tokenizers", "safetensors", "scikit-learn", "numpy", "pandas", "scipy", "joblib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "schema_version": 1, "phase": "4B.3.1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "repository_head": git("rev-parse", "HEAD", root=root),
        "branch": git("branch", "--show-current", root=root),
        "scope": "metadata and byte identity only; no inference, fitting, independent records or outcomes",
        "independent_prediction_records_opened": False, "independent_metrics_opened": False,
        "model_loaded": False, "archive_extracted": False,
        "platform_approval_changed": False, "entries": entries, "archives": archives,
        "summary": dict(Counter(e["verification_status"] for e in entries)),
        "authoritative_development_contract": authoritative["historical_validation_contract"],
        "recorded_scientific_runtime": protocol["runtime"],
        "inspection_interpreter_packages": packages,
        "limitations": ["No native model replay performed.", "Present external archives are not staged runtime bundles.",
                       "Local raw-byte mismatches are not normalized or silently repaired.",
                       "Expected hashes are preserved evidence pins, not independent signatures.",
                       "Untracked ignored artifacts are not guaranteed by a Git checkout.", baseline_location_note],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-archive", type=Path)
    parser.add_argument("--recovery-archive", type=Path)
    parser.add_argument("--output", type=Path, help="New file only; refuses overwrite")
    args = parser.parse_args()
    # Refuse an existing output before the potentially lengthy archive reads.
    if args.output and args.output.exists():
        parser.error("Output already exists; choose a new inspection snapshot")
    result = reconcile(original_archive=args.original_archive, recovery_archive=args.recovery_archive)
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
        print(json.dumps({"output": str(args.output), "entries": len(result["entries"]), "summary": result["summary"]}))
    else:
        sys.stdout.write(payload)


if __name__ == "__main__":
    main()
