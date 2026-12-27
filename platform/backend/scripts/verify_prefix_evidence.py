"""Read-only inventory for the six-model historical prefix verification gate."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.intelligence.recovery.archive import safe_open
from app.intelligence.scientific_registry import ROOT, load_scientific_registry
from scripts.stage_scientific_artifacts import destination, external

MANIFEST_COMMIT = "2ee92b85d36a9af93e3d061a9195fa261526fd1c"
RECORDS = "reports/codejit_extraction_v1/records/"


def rows(raw):
    return csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))


def verify_manifest(raw, expected_hash, subset, count, repos):
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError("development_manifest_fingerprint_mismatch")
    result = {}
    for row in rows(raw):
        identity = row["repo"], row["commit_id"]
        key = hashlib.sha256("\0".join(identity).encode()).hexdigest()[:24]
        if (identity in result or row["label"] not in ("0", "1") or row["subset"] != subset
            or row["patch_valid"].lower() != "true" or row["patch_path"] != f"{RECORDS}{key}.diff.gz"):
            raise ValueError("invalid_development_manifest_row")
        result[identity] = (row["label"], key)
    if len(result) != count or len({repo for repo, _ in result}) != repos:
        raise ValueError("development_allocation_mismatch")
    return result


def verify_predictions(raw, pin, validation):
    if len(raw) != pin.size or hashlib.sha256(raw).hexdigest() != pin.sha256:
        raise ValueError("development_prediction_fingerprint_mismatch")
    ordered = []
    seen = set()
    for row in rows(raw):
        identity = row["repo"], row["commit_id"]
        score = float(row["probability_positive"])
        if (identity in seen or identity not in validation or row["label"] != validation[identity][0]
            or not math.isfinite(score) or not 0 <= score <= 1 or int(row["predicted"]) != int(score >= 0.5)):
            raise ValueError("invalid_development_prediction_row")
        seen.add(identity)
        ordered.append(identity)
    if seen != validation.keys():
        raise ValueError("development_prediction_allocation_mismatch")
    return {"rows": len(ordered), "sha256": pin.sha256,
            "canonical_order": ordered == sorted(validation)}


def inventory(root):
    registry = load_scientific_registry()
    policy = registry.development
    allocations = {}
    for subset, filename in (("train", "train"), ("validation", "val")):
        path = f"reports/codejit_train_val_v3/{filename}_manifest.csv"
        raw = subprocess.check_output(["git", "show", f"{MANIFEST_COMMIT}:{path}"], cwd=ROOT)
        allocations[subset] = verify_manifest(raw, policy[f"{subset}_manifest_sha256"], subset,
                                              policy[f"{subset}_commits"], policy[f"{subset}_repositories"])
    validation = allocations["validation"]
    if {repo for repo, _ in allocations["train"]} & {repo for repo, _ in validation}:
        raise ValueError("development_repository_overlap")
    tree = subprocess.check_output(["git", "ls-tree", "-r", "-z", "--name-only", "HEAD", "--", RECORDS],
                                   cwd=ROOT).decode("utf-8")
    paths = set(tree.split("\0"))
    pairs = {subset: sum(f"{RECORDS}{key}.diff.gz" in paths and f"{RECORDS}{key}.json" in paths
                         for _, key in allocation.values()) for subset, allocation in allocations.items()}
    predictions = {}
    for item in registry.candidates:
        if item.category != "transformers":
            continue
        pin, = (pin for pin in item.files if pin.destination == "development/validation_predictions.csv")
        with safe_open(destination(root, item) / pin.destination) as stream:
            predictions[item.candidate] = verify_predictions(stream.read(pin.size + 1), pin, validation)
    return {"manifest_commit": MANIFEST_COMMIT, "development": policy, "repository_overlap": 0,
            "git_tree_extraction_pairs": pairs, "predictions": predictions,
            "extraction_provenance": "unapproved", "semantic_label_mapping": "pending",
            "development_replay": "unverified", "platform_approval": "disabled"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = inventory(external(args.root))
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"Development evidence rejected ({type(exc).__name__}).\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
