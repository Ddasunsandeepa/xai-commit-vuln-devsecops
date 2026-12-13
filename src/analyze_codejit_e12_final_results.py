
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from codejit_e12_evaluation_metrics import (
    evaluate_binary,
    paired_repository_f1_bootstrap
)


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--predictions", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--execution-record", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    prediction_path = Path(args.predictions)
    protocol_path = Path(args.protocol)
    execution_path = Path(args.execution_record)

    protocol = json.loads(
        protocol_path.read_text()
    )

    execution = json.loads(
        execution_path.read_text()
    )

    assert protocol["status"] == "frozen"
    assert execution["status"] == "completed"
    assert execution["verification_passed"] is True
    assert execution["repository_overlap"] == 0

    assert execution["protocol_sha256"] == (
        sha256_file(protocol_path)
    )

    assert execution["predictions_sha256"] == (
        sha256_file(prediction_path)
    )

    df = pd.read_csv(prediction_path)

    required = {
        "repo",
        "commit_id",
        "label",
        "candidate",
        "score"
    }

    assert required.issubset(df.columns)

    assert not df[list(required)].isna().any().any()

    keys = ["repo", "commit_id"]

    assert not df.duplicated(
        keys + ["candidate"]
    ).any()

    expected_candidates = set(
        protocol["evaluation_candidates"]
    )

    assert set(df["candidate"]) == expected_candidates

    expected_commits = int(
        execution["evaluated_commits"]
    )

    expected_repos = int(
        execution["evaluated_repositories"]
    )

    threshold = float(
        protocol["primary_configuration"][
            "classification_threshold"
        ]
    )

    frames = {}
    rows = []

    reference_keys = None
    reference_labels = None

    for candidate, frame in df.groupby("candidate"):

        frame = frame.sort_values(
            keys
        ).reset_index(drop=True)

        assert len(frame) == expected_commits
        assert frame["repo"].nunique() == expected_repos

        current_keys = frame[keys]

        if reference_keys is None:

            reference_keys = current_keys.copy()
            reference_labels = frame["label"].to_numpy()

        else:

            assert current_keys.equals(reference_keys)

            assert np.array_equal(
                frame["label"].to_numpy(),
                reference_labels
            )

        metrics = evaluate_binary(
            frame["label"],
            frame["score"],
            threshold
        )

        rows.append({
            "candidate": candidate,
            **metrics
        })

        frames[candidate] = frame

    metrics_df = pd.DataFrame(rows)

    primary = protocol["primary_hypothesis"]

    candidate = frames[primary["candidate"]]
    reference = frames[primary["comparator"]]

    statistics = protocol["statistics"]

    comparison, replicates = (
        paired_repository_f1_bootstrap(
            candidate["repo"],
            candidate["label"],
            candidate["score"],
            reference["score"],
            threshold=threshold,
            replicates=statistics["replicates"],
            seed=statistics["seed"]
        )
    )

    comparison["candidate"] = primary["candidate"]
    comparison["reference"] = primary["comparator"]

    # Preserve paired classification transitions.

    y = candidate["label"].to_numpy()

    pred_candidate = (
        candidate["score"].to_numpy() >= threshold
    )

    pred_reference = (
        reference["score"].to_numpy() >= threshold
    )

    transitions = {
        "false_negatives_recovered": int(
            ((y == 1) & ~pred_reference
             & pred_candidate).sum()
        ),
        "true_positives_lost": int(
            ((y == 1) & pred_reference
             & ~pred_candidate).sum()
        ),
        "false_positives_introduced": int(
            ((y == 0) & ~pred_reference
             & pred_candidate).sum()
        ),
        "false_positives_corrected": int(
            ((y == 0) & pred_reference
             & ~pred_candidate).sum()
        )
    }

    lower = comparison["ci_lower"]
    upper = comparison["ci_upper"]

    if lower > 0:

        interpretation = (
            "The primary comparison supports a positive "
            "F1 difference under the frozen evaluation "
            "and repository-bootstrap assumptions."
        )

    elif upper < 0:

        interpretation = (
            "The primary comparison supports a negative "
            "F1 difference."
        )

    else:

        interpretation = (
            "The primary confidence interval includes "
            "zero. A positive F1 improvement is not "
            "established."
        )

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)

    metrics_df.to_csv(
        out / "independent_metrics.csv",
        index=False,
        mode="x"
    )

    pd.DataFrame({
        "replicate": np.arange(len(replicates)),
        "f1_difference": replicates
    }).to_csv(
        out / "primary_bootstrap_replicates.csv",
        index=False,
        mode="x"
    )

    summary = {
        "experiment": "E12-E",
        "evaluated_commits": expected_commits,
        "evaluated_repositories": expected_repos,
        "primary_comparison": comparison,
        "paired_transitions": transitions,
        "interpretation": interpretation,
        "secondary_comparisons_exploratory": True,
        "test_based_tuning_performed": False,
        "protocol_sha256": sha256_file(protocol_path),
        "prediction_sha256": sha256_file(prediction_path)
    }

    with (out / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2)

    print(metrics_df.to_string(index=False))
    print(json.dumps(summary, indent=2))

    print("\nE12-E SCIENTIFIC ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
