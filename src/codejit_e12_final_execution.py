
"""Final CodeJIT evaluation execution contract."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from codejit_e12_extraction_contract import (
    validate_cohort,
    load_accounted_records
)

from codejit_e12_unified_runner import (
    CANDIDATES,
    run_candidates
)


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def write_json(path, payload):

    with Path(path).open("x") as stream:
        json.dump(payload, stream, indent=2)


def verify_predictions(
    predictions,
    records,
    candidates
):

    keys = ["repo", "commit_id", "label"]

    required = set(keys + ["candidate", "score"])

    if not required.issubset(predictions.columns):
        raise ValueError("Missing prediction columns")

    if predictions[list(required)].isna().any().any():
        raise ValueError("Missing prediction values")

    if set(predictions.candidate) != set(candidates):
        raise ValueError("Candidate inventory mismatch")

    if predictions.duplicated(
        ["repo", "commit_id", "candidate"]
    ).any():
        raise ValueError("Duplicate predictions")

    expected = records[keys].sort_values(
        ["repo", "commit_id"]
    ).reset_index(drop=True)

    for candidate, frame in predictions.groupby(
        "candidate"
    ):

        actual = frame[keys].sort_values(
            ["repo", "commit_id"]
        ).reset_index(drop=True)

        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_dtype=False
        )

        scores = frame.score.to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(scores).all():
            raise ValueError("Non-finite scores")

        if not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("Invalid probabilities")

    if len(predictions) != len(records) * len(candidates):
        raise ValueError("Prediction count mismatch")

    return True


def execute(
    manifest,
    extraction_root,
    forbidden_repositories,
    protocol_path,
    output,
    checkpoints,
    baseline_models,
    calibrator,
    inference_function=run_candidates,
    development_verification=False
):

    protocol_path = Path(protocol_path)
    output = Path(output)

    protocol = json.loads(
        protocol_path.read_text()
    )

    if development_verification:

        if protocol["status"] != "development_verification":
            raise ValueError("Invalid development protocol")

        expected_commits = 323
        expected_repositories = 63

    else:

        if protocol["status"] != "frozen":
            raise ValueError("Protocol not frozen")

        if not protocol["independent_cohort"]["access_authorized"]:
            raise ValueError("Independent execution not authorized")

        expected_commits = protocol[
            "independent_cohort"
        ]["expected_manifest_commits"]

        expected_repositories = protocol[
            "independent_cohort"
        ]["expected_manifest_repositories"]

        if inference_function is not run_candidates:
            raise ValueError("Independent inference substitution prohibited")

        if "split" not in manifest.columns:
            raise ValueError("Missing independent split")

        if not manifest.split.eq("test").all():
            raise ValueError("Unexpected independent split")

    if tuple(protocol["evaluation_candidates"]) != CANDIDATES:
        raise ValueError("Frozen candidate mismatch")

    manifest = validate_cohort(
        manifest,
        expected_commits,
        expected_repositories,
        forbidden_repositories
    )

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    write_json(
        output / "execution_started.json",
        {
            "status": "started",
            "development_verification": development_verification,
            "protocol_sha256": sha256_file(protocol_path)
        }
    )

    records, accounting = load_accounted_records(
        manifest,
        extraction_root
    )

    accounting.to_csv(
        output / "extraction_accounting.csv",
        index=False,
        mode="x"
    )

    if records.empty:
        raise ValueError("No evaluable commits")

    if records.label.nunique() != 2:
        raise ValueError("Evaluable cohort lacks both classes")

    predictions, structural_audit = inference_function(
        records=records,
        checkpoints=checkpoints,
        baseline_models=baseline_models,
        calibrator=calibrator,
        device="cuda:0"
    )

    verify_predictions(
        predictions,
        records,
        CANDIDATES
    )

    prediction_path = output / "predictions.csv"

    predictions.to_csv(
        prediction_path,
        index=False,
        mode="x"
    )

    structural_audit.to_csv(
        output / "structural_audit.csv",
        index=False,
        mode="x"
    )

    execution = {
        "status": (
            "development_verified"
            if development_verification
            else "completed"
        ),
        "verification_passed": True,
        "development_verification": development_verification,
        "repository_overlap": 0,
        "manifest_commits": len(manifest),
        "manifest_repositories": int(
            manifest.repo.nunique()
        ),
        "evaluated_commits": len(records),
        "evaluated_repositories": int(
            records.repo.nunique()
        ),
        "failed_extractions": int(
            accounting.status.eq("failed").sum()
        ),
        "extraction_coverage": (
            len(records) / len(manifest)
        ),
        "candidate_count": len(CANDIDATES),
        "prediction_count": len(predictions),
        "protocol_sha256": sha256_file(protocol_path),
        "predictions_sha256": sha256_file(prediction_path),
        "accounting_sha256": sha256_file(
            output / "extraction_accounting.csv"
        ),
        "structural_audit_sha256": sha256_file(
            output / "structural_audit.csv"
        ),
        "heldout_test_accessed": not development_verification
    }

    write_json(
        output / "execution_record.json",
        execution
    )

    return execution
