"""Audit only frozen development extraction pairs. Output is evidence, never approval."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.intelligence.recovery.archive import safe_open
from app.intelligence.recovery.verification import parse_json
from app.intelligence.scientific_registry import ROOT, load_scientific_registry
from scripts.verify_prefix_evidence import MANIFEST_COMMIT, RECORDS, frozen_allocations

PATCH_LIMIT = 16 * 1024**2
METADATA_LIMIT = 1024**2
REPLAY_PATCH_LIMIT = 2 * 1024**2
REPLAY_MESSAGE_LIMIT = 65536
EXTRACTION_COMMIT = "4d2085f86155718190b771194c82fce7e30cd16b"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git_blob_identity(path, limit):
    with safe_open(path) as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > limit:
            raise ValueError("historical_comparison_size_limit")
        digest = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
        remaining = size
        while remaining:
            block = stream.read(min(65536, remaining))
            if not block:
                raise ValueError("historical_comparison_size_mismatch")
            remaining -= len(block)
            digest.update(block)
        if stream.read(1):
            raise ValueError("historical_comparison_size_mismatch")
    return digest.hexdigest()


def historical_validation():
    registry = load_scientific_registry()
    validation = frozen_allocations(registry)["validation"]
    paths = [f"{RECORDS}{entry.key}{suffix}" for entry in validation.values()
             for suffix in (".json", ".diff.gz")]
    historical = {}
    for offset in range(0, len(paths), 48):
        chunk = paths[offset:offset + 48]
        raw = subprocess.check_output(
            ["git", "--literal-pathspecs", "ls-tree", "-z", EXTRACTION_COMMIT, "--", *chunk], cwd=ROOT
        ).decode("utf8")
        for line in filter(None, raw.split("\0")):
            metadata, name = line.split("\t", 1)
            mode, kind, blob = metadata.split()
            if name not in chunk or mode != "100644" or kind != "blob" or name in historical:
                raise ValueError("unexpected_historical_extraction_tree_entry")
            historical[name] = blob
    result = {"extraction_commit": EXTRACTION_COMMIT, "scope": "validation", "review_status": "unapproved"}
    for suffix, limit in ((".json", METADATA_LIMIT), (".diff.gz", PATCH_LIMIT)):
        counts = {"match": 0, "different": 0, "crlf_to_lf_match": 0,
                  "historical_missing": 0, "checkout_unavailable": 0}
        for name in (path for path in paths if path.endswith(suffix)):
            if name not in historical:
                counts["historical_missing"] += 1
                continue
            try:
                observed = git_blob_identity(ROOT / name, limit)
                if observed != historical[name] and suffix == ".json":
                    with safe_open(ROOT / name) as stream:
                        metadata = stream.read(limit + 1)
                    if len(metadata) > limit:
                        raise ValueError("historical_comparison_size_limit")
                    normalized = metadata.replace(b"\r\n", b"\n")
                    blob = hashlib.sha1(f"blob {len(normalized)}\0".encode() + normalized, usedforsecurity=False)
                    counts["crlf_to_lf_match"] += blob.hexdigest() == historical[name]
            except (OSError, ValueError):
                counts["checkout_unavailable"] += 1
                continue
            counts["match" if observed == historical[name] else "different"] += 1
        result[suffix] = counts
    return result


def audit_pair(records, identity, entry):
    metadata_path = records / f"{entry.key}.json"
    patch_path = records / f"{entry.key}.diff.gz"
    with safe_open(metadata_path) as stream:
        raw_metadata = stream.read(METADATA_LIMIT + 1)
    if len(raw_metadata) > METADATA_LIMIT:
        raise ValueError("metadata_limit")
    metadata = parse_json(raw_metadata)
    if (not isinstance(metadata, dict)
        or (metadata.get("repo"), metadata.get("commit_id")) != identity
        or type(metadata.get("label")) is not int or metadata["label"] != int(entry.label)
        or metadata.get("status") != "ok" or metadata.get("split") != "train"
        or metadata.get("patch_path") != f"{RECORDS}{entry.key}.diff.gz"
        or type(metadata.get("diff_bytes")) is not int or metadata["diff_bytes"] != entry.patch_bytes):
        raise ValueError("extraction_metadata_mismatch")
    historical_digest = metadata.get("diff_sha256")
    if not isinstance(historical_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", historical_digest):
        raise ValueError("missing_recorded_patch_digest")
    message = next((metadata[field] for field in ("message", "commit_message", "full_message")
                    if isinstance(metadata.get(field), str) and metadata[field].strip()), None)
    if message is None:
        raise ValueError("missing_historical_message")
    message_bytes = message.encode("utf-8")
    if not 0 < entry.patch_bytes <= PATCH_LIMIT:
        raise ValueError("patch_audit_limit")
    with safe_open(patch_path) as stream:
        if os.fstat(stream.fileno()).st_size > PATCH_LIMIT:
            raise ValueError("compressed_patch_audit_limit")
        hashed = hashlib.sha256()
        remaining = entry.patch_bytes
        marker = b"diff --git "
        previous = b""
        has_header = False
        with gzip.GzipFile(fileobj=stream) as decompressed:
            while remaining:
                block = decompressed.read(min(65536, remaining))
                if not block:
                    raise ValueError("patch_length_mismatch")
                remaining -= len(block)
                hashed.update(block)
                has_header |= marker in previous + block
                previous = block[-(len(marker) - 1):]
            if decompressed.read(1):
                raise ValueError("patch_length_mismatch")
    digest = hashed.hexdigest()
    if digest != historical_digest or not has_header:
        raise ValueError("recorded_patch_digest_or_header_mismatch")
    return {
        "observed_patch_sha256": digest, "recorded_metadata_patch_sha256": historical_digest,
        "observed_historical_message_sha256": sha(message_bytes), "observed_metadata_sha256": sha(raw_metadata),
        "patch_bytes": entry.patch_bytes, "message_bytes": len(message_bytes),
        "within_replay_transport_limits": (entry.patch_bytes <= REPLAY_PATCH_LIMIT
                                            and len(message_bytes) <= REPLAY_MESSAGE_LIMIT),
    }


def audit():
    registry = load_scientific_registry()
    allocations = frozen_allocations(registry)
    results = {"manifest_commit": MANIFEST_COMMIT, "manifest_policy": registry.development,
               "review_status": "unapproved", "summary": {}, "records": []}
    for subset, allocation in allocations.items():
        stats = {"rows": len(allocation), "metadata_consistent": 0, "missing": 0, "inconsistent": 0,
                 "over_replay_transport_limit": 0, "max_patch_bytes": 0, "max_message_bytes": 0}
        for identity, entry in sorted(allocation.items()):
            record = {"subset": subset, "repo": identity[0], "commit_id": identity[1], "record_key": entry.key}
            try:
                observation = audit_pair(ROOT / RECORDS, identity, entry)
            except FileNotFoundError:
                stats["missing"] += 1
                record["status"] = "missing"
            except (OSError, ValueError, EOFError, zlib.error) as exc:
                stats["inconsistent"] += 1
                record.update(status="inconsistent", error_type=type(exc).__name__)
            else:
                stats["metadata_consistent"] += 1
                stats["over_replay_transport_limit"] += not observation["within_replay_transport_limits"]
                for field in ("patch_bytes", "message_bytes"):
                    stats[f"max_{field}"] = max(stats[f"max_{field}"], observation[field])
                record.update(status="metadata_consistent", **observation)
            results["records"].append(record)
        results["summary"][subset] = stats
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="Include development identities and observed digests")
    parser.add_argument("--historical-validation", action="store_true", help="Compare exact validation paths with the historical Git tree")
    args = parser.parse_args()
    try:
        if args.historical_validation:
            if args.details:
                parser.error("--details is only available for the extraction audit")
            print(json.dumps(historical_validation(), indent=2))
            return 0
        result = audit()
    except (ValueError, OSError, KeyError, csv.Error, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"Development audit rejected ({type(exc).__name__}).\n")
    if not args.details:
        result.pop("records")
    print(json.dumps(result, indent=2))
    return int(any(stats["missing"] or stats["inconsistent"] for stats in result["summary"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
