
"""Strict extraction accounting for final evaluation."""

import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd


KEYS = ["repo", "commit_id", "label"]


def validate_cohort(
    manifest,
    expected_commits,
    expected_repositories,
    forbidden_repositories
):

    manifest = manifest.copy()

    if not set(KEYS).issubset(manifest.columns):
        raise ValueError("Missing manifest columns")

    if manifest[KEYS].isna().any().any():
        raise ValueError("Missing commit identity or label")

    if len(manifest) != expected_commits:
        raise ValueError("Unexpected cohort size")

    if manifest.repo.nunique() != expected_repositories:
        raise ValueError("Unexpected repository count")

    if manifest.duplicated(
        ["repo", "commit_id"]
    ).any():
        raise ValueError("Duplicate commit identities")

    if not manifest.label.isin([0, 1]).all():
        raise ValueError("Invalid binary labels")

    normalize = lambda value: str(value).strip().casefold()

    overlap = (
        {normalize(x) for x in manifest.repo}
        & {normalize(x) for x in forbidden_repositories}
    )

    if overlap:
        raise ValueError("Repository isolation violation")

    return manifest.sort_values(
        ["repo", "commit_id"]
    ).reset_index(drop=True)


def load_accounted_records(manifest, extraction_root):

    root = Path(extraction_root) / "records"

    records = []
    accounting = []

    for row in manifest.itertuples(index=False):

        repo = str(row.repo)
        commit = str(row.commit_id)
        label = int(row.label)

        key = hashlib.sha256(
            f"{repo}\0{commit}".encode()
        ).hexdigest()[:24]

        metadata_path = root / f"{key}.json"
        patch_path = root / f"{key}.diff.gz"

        identity = {
            "repo": repo,
            "commit_id": commit,
            "label": label
        }

        if not metadata_path.is_file():
            raise ValueError(
                "Extraction accounting incomplete"
            )

        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        for field, value in identity.items():

            if metadata.get(field) != value:
                raise ValueError(
                    f"Extraction identity mismatch: {field}"
                )

        if hasattr(row, "split"):

            if metadata.get("split") != row.split:
                raise ValueError("Extraction split mismatch")

        status = metadata.get("status")

        if status == "failed":

            reason = metadata.get("error")

            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("Missing extraction failure reason")

            accounting.append({
                **identity,
                "status": "failed",
                "reason": reason,
                "patch_bytes": 0,
                "patch_sha256": ""
            })

            continue

        if status != "ok":
            raise ValueError("Unknown extraction status")

        if not patch_path.is_file():
            raise ValueError("Missing successful patch")

        with gzip.open(patch_path, "rb") as stream:
            raw = stream.read()

        digest = hashlib.sha256(raw).hexdigest()

        if len(raw) != metadata["diff_bytes"]:
            raise ValueError("Patch byte count mismatch")

        if digest != metadata["diff_sha256"]:
            raise ValueError("Patch digest mismatch")

        if b"diff --git " not in raw:

            accounting.append({
                **identity,
                "status": "failed",
                "reason": "invalid_git_patch",
                "patch_bytes": len(raw),
                "patch_sha256": digest
            })

            continue

        message = metadata.get("message", "")

        if not isinstance(message, str):
            raise ValueError("Invalid message type")

        records.append({
            **identity,
            "message": message,
            "code": raw[:32768].decode(
                "utf-8", errors="replace"
            ),
            "full_patch": raw.decode(
                "utf-8", errors="replace"
            )
        })

        accounting.append({
            **identity,
            "status": "ok",
            "reason": "",
            "patch_bytes": len(raw),
            "patch_sha256": digest
        })

    accounting = pd.DataFrame(accounting)

    records = pd.DataFrame(
        records,
        columns=KEYS + [
            "message", "code", "full_patch"
        ]
    )

    if len(accounting) != len(manifest):
        raise ValueError("Incomplete accounting")

    if len(records) != accounting.status.eq("ok").sum():
        raise ValueError("Successful record count mismatch")

    return records, accounting
