"""Read-only inventory for the six-model historical prefix verification gate."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.intelligence.recovery.archive import safe_open
from app.intelligence.scientific_registry import ROOT, load_scientific_registry
from scripts.stage_scientific_artifacts import destination, external

MANIFEST_COMMIT = "2ee92b85d36a9af93e3d061a9195fa261526fd1c"
RECORDS = "reports/codejit_extraction_v1/records/"


class ManifestEntry(NamedTuple):
    label: str
    key: str
    patch_bytes: int


def rows(raw, required):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    names = reader.fieldnames or []
    if len(names) != len(set(names)) or not required <= set(names):
        raise ValueError("invalid_development_csv_header")
    for row in reader:
        if None in row or None in row.values():
            raise ValueError("invalid_development_csv_width")
        yield row


def verify_manifest(raw, expected_hash, subset, count, repos):
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError("development_manifest_fingerprint_mismatch")
    result = {}
    for row in rows(raw, {"repo", "commit_id", "label", "subset", "patch_valid", "patch_path", "patch_bytes", "status"}):
        identity = row["repo"], row["commit_id"]
        key = hashlib.sha256("\0".join(identity).encode()).hexdigest()[:24]
        if (not re.fullmatch(r"[^\s\x00-\x1f\x7f]{1,512}", identity[0])
            or not re.fullmatch(r"[0-9a-f]{40}", identity[1]) or identity in result
            or row["label"] not in ("0", "1") or row["subset"] != subset or row["status"] != "ok"
            or not re.fullmatch(r"[1-9][0-9]{0,8}", row["patch_bytes"])
            or row["patch_valid"].lower() != "true" or row["patch_path"] != f"{RECORDS}{key}.diff.gz"):
            raise ValueError("invalid_development_manifest_row")
        result[identity] = ManifestEntry(row["label"], key, int(row["patch_bytes"]))
    if len(result) != count or len({repo for repo, _ in result}) != repos:
        raise ValueError("development_allocation_mismatch")
    return result


def verify_predictions(raw, pin, validation):
    if len(raw) != pin.size or hashlib.sha256(raw).hexdigest() != pin.sha256:
        raise ValueError("development_prediction_fingerprint_mismatch")
    ordered = []
    seen = set()
    for row in rows(raw, {"repo", "commit_id", "label", "probability_positive", "predicted"}):
        identity = row["repo"], row["commit_id"]
        score = float(row["probability_positive"])
        if (identity in seen or identity not in validation or row["label"] != validation[identity][0]
            or not math.isfinite(score) or not 0 <= score <= 1 or int(row["predicted"]) != int(score >= 0.5)):
            raise ValueError("invalid_development_prediction_row")
        seen.add(identity)
        ordered.append(identity)
    if seen != validation.keys():
        raise ValueError("development_prediction_allocation_mismatch")
    if ordered != sorted(validation):
        raise ValueError("development_prediction_order_mismatch")
    return {"rows": len(ordered), "sha256": pin.sha256, "canonical_order": True}


def frozen_allocations(registry):
    policy = registry.development
    allocations = {}
    for subset, filename in (("train", "train"), ("validation", "val")):
        path = f"reports/codejit_train_val_v3/{filename}_manifest.csv"
        raw = subprocess.check_output(["git", "show", f"{MANIFEST_COMMIT}:{path}"], cwd=ROOT)
        allocations[subset] = verify_manifest(raw, policy[f"{subset}_manifest_sha256"], subset,
                                              policy[f"{subset}_commits"], policy[f"{subset}_repositories"])
    if ({repo.casefold() for repo, _ in allocations["train"]}
        & {repo.casefold() for repo, _ in allocations["validation"]}):
        raise ValueError("development_repository_overlap")
    return allocations


def inventory(root):
    registry = load_scientific_registry()
    allocations = frozen_allocations(registry)
    validation = allocations["validation"]
    pairs = {subset: sum(all((ROOT / RECORDS / f"{entry.key}{suffix}").is_file()
                             for suffix in (".diff.gz", ".json"))
                         for entry in allocation.values()) for subset, allocation in allocations.items()}
    predictions = {}
    for item in registry.candidates:
        if item.category != "transformers":
            continue
        pin, = (pin for pin in item.files if pin.destination == "development/validation_predictions.csv")
        with safe_open(destination(root, item) / pin.destination) as stream:
            predictions[item.candidate] = verify_predictions(stream.read(pin.size + 1), pin, validation)
    return {"manifest_commit": MANIFEST_COMMIT, "development": registry.development, "repository_overlap": 0,
            "checkout_extraction_pairs": pairs, "predictions": predictions,
            "extraction_provenance": "unapproved", "semantic_label_mapping": "pending",
            "development_replay": "unverified", "platform_approval": "disabled"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = inventory(external(args.root))
    except (ValueError, OSError, KeyError, csv.Error, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"Development evidence rejected ({type(exc).__name__}).\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
