from pathlib import Path
import hashlib
import json
import subprocess
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[1]

C4 = ROOT / "reports/codejit_e11c4_selection_inference"
OUT = ROOT / "reports/codejit_e11d1_clustered_bootstrap"

VAL = ROOT / "reports/codejit_train_val_v3/val_manifest.csv"

KEYS = ["repo", "commit_id"]

METHODS = [
    "contiguous",
    "uniform",
    "greedy",
    "random_42",
    "random_123",
    "random_2026"
]

REFERENCES = [
    "contiguous",
    "uniform",
    "random_42",
    "random_123",
    "random_2026"
]

BUDGETS = [1, 2, 4, 8, 16, 32, 64]

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "mcc",
    "roc_auc",
    "average_precision"
]


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_divide(a, b, default=0.0):

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    shape = np.broadcast_shapes(a.shape, b.shape)

    result = np.full(shape, default, dtype=np.float64)

    np.divide(a, b, out=result, where=b != 0)

    return result


def classification_metrics(weights, y, pred):

    weights = np.asarray(weights, dtype=np.float64)

    tn = weights @ ((y == 0) & (pred == 0))
    fp = weights @ ((y == 0) & (pred == 1))
    fn = weights @ ((y == 1) & (pred == 0))
    tp = weights @ ((y == 1) & (pred == 1))

    total = tn + fp + fn + tp

    return {
        "accuracy": safe_divide(tp + tn, total),
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "f1": safe_divide(2 * tp, 2 * tp + fp + fn),
        "mcc": safe_divide(
            tp * tn - fp * fn,
            np.sqrt(
                (tp + fp)
                * (tp + fn)
                * (tn + fp)
                * (tn + fn)
            )
        )
    }


def ranking_metrics(weights, y, scores):

    order = np.argsort(-scores, kind="stable")

    sorted_scores = scores[order]
    sorted_y = y[order]

    # End positions of equal-score groups.
    ends = np.r_[
        np.flatnonzero(
            sorted_scores[:-1] != sorted_scores[1:]
        ),
        len(scores) - 1
    ]

    auc_parts = []
    ap_parts = []

    # Bound temporary array sizes.
    for start in range(0, len(weights), 512):

        w = weights[start:start + 512, order]

        positive = w * sorted_y
        negative = w * (1 - sorted_y)

        tp = np.cumsum(positive, axis=1)[:, ends]
        fp = np.cumsum(negative, axis=1)[:, ends]

        total_pos = tp[:, -1]
        total_neg = fp[:, -1]

        valid = (total_pos > 0) & (total_neg > 0)

        tpr = safe_divide(tp, total_pos[:, None])
        fpr = safe_divide(fp, total_neg[:, None])

        tpr = np.column_stack([
            np.zeros(len(w)), tpr
        ])

        fpr = np.column_stack([
            np.zeros(len(w)), fpr
        ])

        auc = np.sum(
            np.diff(fpr, axis=1)
            * (tpr[:, 1:] + tpr[:, :-1])
            / 2,
            axis=1
        )

        precision = safe_divide(tp, tp + fp)

        ap = np.sum(
            np.diff(tpr, axis=1) * precision,
            axis=1
        )

        auc[~valid] = np.nan
        ap[~valid] = np.nan

        auc_parts.append(auc)
        ap_parts.append(ap)

    return {
        "roc_auc": np.concatenate(auc_parts),
        "average_precision": np.concatenate(ap_parts)
    }


def evaluate(weights, y, pred, scores):

    result = classification_metrics(weights, y, pred)

    result.update(
        ranking_metrics(weights, y, scores)
    )

    return result


def sklearn_reference(y, pred, scores, weights):

    result = {
        "accuracy": accuracy_score(
            y, pred, sample_weight=weights
        ),
        "precision": precision_score(
            y, pred, sample_weight=weights,
            zero_division=0
        ),
        "recall": recall_score(
            y, pred, sample_weight=weights,
            zero_division=0
        ),
        "f1": f1_score(
            y, pred, sample_weight=weights,
            zero_division=0
        ),
        "mcc": matthews_corrcoef(
            y, pred, sample_weight=weights
        )
    }

    active = weights > 0

    if np.unique(y[active]).size == 2:

        result["roc_auc"] = roc_auc_score(
            y, scores, sample_weight=weights
        )

        result["average_precision"] = (
            average_precision_score(
                y, scores, sample_weight=weights
            )
        )

    else:

        result["roc_auc"] = np.nan
        result["average_precision"] = np.nan

    return result


def self_test():

    y = np.array([0, 1, 0, 1, 1, 0])

    scores = np.array([
        0.1, 0.8, 0.8, 0.5, 0.2, 0.5
    ])

    pred = (scores >= 0.5).astype(int)

    weights = np.array([
        [1, 1, 1, 1, 1, 1],
        [2, 0, 3, 1, 2, 1],
        [0, 1, 0, 2, 3, 0],
        [1, 0, 2, 0, 0, 1],
        [0, 0, 0, 0, 1, 1]
    ])

    result = evaluate(weights, y, pred, scores)

    for i, w in enumerate(weights):

        expected = sklearn_reference(
            y, pred, scores, w
        )

        for metric in METRICS:

            np.testing.assert_allclose(
                result[metric][i],
                expected[metric],
                atol=1e-12,
                rtol=0,
                equal_nan=True
            )

    # Explicit replication versus weighted evaluation.
    indices = np.repeat(
        np.arange(len(y)),
        weights[1]
    )

    replicated = evaluate(
        np.ones((1, len(indices))),
        y[indices],
        pred[indices],
        scores[indices]
    )

    for metric in METRICS:

        np.testing.assert_allclose(
            replicated[metric][0],
            result[metric][1],
            atol=1e-12,
            rtol=0,
            equal_nan=True
        )

    print("Synthetic weighted metric tests: PASSED")


def verify_inputs():

    protocol = json.loads(
        (OUT / "protocol.json").read_text()
    )

    assert protocol["heldout_test_accessed"] is False

    assert protocol["training_performed"] is False

    assert protocol["inference_performed"] is False

    assert protocol["bootstrap"]["iterations"] == 10000

    assert protocol["bootstrap"]["seed"] == 42

    assert protocol["primary_comparison"] == {
        "method": "greedy",
        "reference": "contiguous",
        "budget": 8,
        "aggregation": "max",
        "metric": "f1",
        "threshold": 0.5
    }

    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True
    ).strip()

    assert head == protocol["source_git_commit"]

    for relative, digest in protocol["fingerprints"].items():

        assert sha256_file(ROOT / relative) == digest

        print("PASS | Input:", relative)

    summary = json.loads(
        (C4 / "summary.json").read_text()
    )

    assert summary["heldout_test_accessed"] is False
    assert summary["training_performed"] is False

    assert summary["window_reference_parity"]["passed"]
    assert summary["commit_reference_parity"]["passed"]

    return protocol


def load_inputs():

    manifest = pd.read_csv(VAL)

    predictions = pd.read_csv(
        C4 / "commit_predictions.csv"
    )

    metrics = pd.read_csv(
        C4 / "budget_metrics.csv"
    )

    assert len(manifest) == 323
    assert manifest["repo"].nunique() == 63

    assert not manifest.duplicated(KEYS).any()

    assert set(manifest["subset"]).issubset(
        {"val", "validation"}
    )

    assert manifest["label"].value_counts().to_dict() == {
        1: 164,
        0: 159
    }

    assert len(predictions) == 40698
    assert len(metrics) == 378

    assert not predictions.duplicated(
        KEYS + ["method", "budget", "aggregation"]
    ).any()

    assert np.isfinite(predictions["score"]).all()

    assert predictions["score"].between(0, 1).all()

    assert predictions["prediction"].eq(
        (predictions["score"] >= 0.5).astype(int)
    ).all()

    assert set(predictions["method"]) == set(METHODS)
    assert set(predictions["budget"]) == set(BUDGETS)

    assert set(predictions["aggregation"]) == {
        "max", "mean", "top3_mean"
    }

    groups = predictions.groupby(
        ["method", "budget", "aggregation"]
    )

    assert len(groups) == 126

    for _, group in groups:

        aligned = manifest[KEYS + ["label"]].merge(
            group[KEYS + ["label"]],
            on=KEYS,
            how="outer",
            suffixes=("_manifest", "_prediction"),
            indicator=True,
            validate="one_to_one"
        )

        assert len(aligned) == 323

        assert aligned["_merge"].eq("both").all()

        assert aligned["label_manifest"].eq(
            aligned["label_prediction"]
        ).all()

    manifest = manifest.sort_values(KEYS).reset_index(drop=True)

    return manifest, predictions, metrics


def align_configuration(
    manifest, predictions, method, budget
):

    frame = predictions[
        (predictions["method"] == method)
        & (predictions["budget"] == budget)
        & (predictions["aggregation"] == "max")
    ]

    aligned = manifest[KEYS + ["label"]].merge(
        frame[KEYS + ["label", "prediction", "score"]],
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("_manifest", "_prediction")
    )

    assert len(aligned) == 323

    assert aligned["label_manifest"].eq(
        aligned["label_prediction"]
    ).all()

    assert not aligned[["score", "prediction"]].isna().any().any()

    return (
        aligned["prediction"].to_numpy(dtype=int),
        aligned["score"].to_numpy(dtype=float)
    )


def summarize_difference(
    values, observed, reference, budget, metric
):

    valid = values[np.isfinite(values)]

    assert len(valid) > 0

    lower, upper = np.quantile(
        valid, [0.025, 0.975]
    )

    return {
        "method": "greedy",
        "reference": reference,
        "budget": budget,
        "aggregation": "max",
        "metric": metric,
        "primary": (
            reference == "contiguous"
            and budget == 8
            and metric == "f1"
        ),
        "observed_difference": float(observed),
        "bootstrap_mean": float(valid.mean()),
        "bootstrap_median": float(np.median(valid)),
        "bootstrap_std": float(valid.std(ddof=1)),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "positive_fraction": float((valid > 0).mean()),
        "zero_fraction": float((valid == 0).mean()),
        "negative_fraction": float((valid < 0).mean()),
        "valid_replicates": len(valid),
        "invalid_replicates": len(values) - len(valid),
        "interval_excludes_zero": bool(
            lower > 0 or upper < 0
        )
    }


def main():

    started = time.perf_counter()

    protocol = verify_inputs()

    self_test()

    manifest, predictions, historical = load_inputs()

    y = manifest["label"].to_numpy(dtype=int)

    repos = sorted(manifest["repo"].unique())

    repo_map = {
        repo: i for i, repo in enumerate(repos)
    }

    cluster_ids = manifest["repo"].map(
        repo_map
    ).to_numpy(dtype=int)

    n_clusters = len(repos)
    n_bootstrap = protocol["bootstrap"]["iterations"]

    rng = np.random.default_rng(
        protocol["bootstrap"]["seed"]
    )

    sampled = rng.integers(
        0,
        n_clusters,
        size=(n_bootstrap, n_clusters)
    )

    multiplicities = np.zeros(
        (n_bootstrap, n_clusters),
        dtype=np.int16
    )

    np.add.at(
        multiplicities,
        (
            np.arange(n_bootstrap)[:, None],
            sampled
        ),
        1
    )

    assert np.all(
        multiplicities.sum(axis=1) == n_clusters
    )

    weights = multiplicities[:, cluster_ids]

    assert weights.shape == (10000, 323)

    observed_weights = np.ones(
        (1, len(manifest)),
        dtype=np.int16
    )

    print("Bootstrap samples:", len(weights))
    print("Repository draws per sample:", n_clusters)
    print("Sampled commit count range:",
          weights.sum(axis=1).min(),
          weights.sum(axis=1).max())

    results = {}
    observed = {}
    configurations = {}

    max_reference_difference = 0.0

    for budget in BUDGETS:

        for method in METHODS:

            pred, scores = align_configuration(
                manifest, predictions, method, budget
            )

            configurations[(method, budget)] = (
                pred, scores
            )

            point = evaluate(
                observed_weights, y, pred, scores
            )

            reference = historical[
                (historical["method"] == method)
                & (historical["budget"] == budget)
                & (historical["aggregation"] == "max")
                & (historical["subset"] == "all")
            ]

            assert len(reference) == 1

            for metric in METRICS:

                difference = abs(
                    point[metric][0]
                    - float(reference.iloc[0][metric])
                )

                max_reference_difference = max(
                    max_reference_difference,
                    difference
                )

                assert difference <= 1e-10, (
                    method, budget, metric, difference
                )

            boot = evaluate(
                weights, y, pred, scores
            )

            # Validate actual bootstrap samples independently.
            for i in [0, 1, 42, 2026, 9999]:

                expected = sklearn_reference(
                    y, pred, scores, weights[i]
                )

                for metric in METRICS:

                    np.testing.assert_allclose(
                        boot[metric][i],
                        expected[metric],
                        atol=1e-10,
                        rtol=0,
                        equal_nan=True
                    )

            observed[(method, budget)] = {
                metric: float(point[metric][0])
                for metric in METRICS
            }

            results[(method, budget)] = boot

            print("PASS | Bootstrap:", method, budget)

    print("Historical metric parity: PASSED")

    # Budget-one equivalence must hold for every replicate.
    for method in METHODS:

        for metric in METRICS:

            np.testing.assert_allclose(
                results[(method, 1)][metric],
                results[("contiguous", 1)][metric],
                atol=1e-12,
                rtol=0,
                equal_nan=True
            )

    rows = []

    replicate_frame = pd.DataFrame({
        "replicate": np.arange(n_bootstrap),
        "sampled_commits": weights.sum(axis=1),
        "sampled_positives": weights @ y,
        "unique_repositories": (
            multiplicities > 0
        ).sum(axis=1)
    })

    # Full metric comparison at the primary budget.
    for reference in REFERENCES:

        for metric in METRICS:

            values = (
                results[("greedy", 8)][metric]
                - results[(reference, 8)][metric]
            )

            point = (
                observed[("greedy", 8)][metric]
                - observed[(reference, 8)][metric]
            )

            rows.append(
                summarize_difference(
                    values, point, reference, 8, metric
                )
            )

            # Store primary-reference replicate differences.
            if reference == "contiguous":

                replicate_frame[
                    f"delta_{metric}"
                ] = values

    # Exploratory F1 sensitivity across other budgets.
    for budget in BUDGETS:

        if budget == 8:
            continue

        for reference in REFERENCES:

            values = (
                results[("greedy", budget)]["f1"]
                - results[(reference, budget)]["f1"]
            )

            point = (
                observed[("greedy", budget)]["f1"]
                - observed[(reference, budget)]["f1"]
            )

            rows.append(
                summarize_difference(
                    values, point, reference, budget, "f1"
                )
            )

    intervals = pd.DataFrame(rows)

    assert len(intervals) == 65

    primary = intervals[intervals["primary"]]

    assert len(primary) == 1

    primary = primary.iloc[0].to_dict()

    # Primary paired error and repository concentration.
    baseline_pred, baseline_scores = configurations[
        ("contiguous", 8)
    ]

    greedy_pred, greedy_scores = configurations[
        ("greedy", 8)
    ]

    baseline_correct = baseline_pred == y
    greedy_correct = greedy_pred == y

    inventory = []

    for i, repo in enumerate(repos):

        mask = cluster_ids == i

        inventory.append({
            "repo": repo,
            "commits": int(mask.sum()),
            "positives": int(y[mask].sum()),
            "negatives": int(
                mask.sum() - y[mask].sum()
            ),
            "prediction_changes": int(
                (mask & (baseline_pred != greedy_pred)).sum()
            ),
            "errors_corrected": int(
                (mask & ~baseline_correct & greedy_correct).sum()
            ),
            "errors_introduced": int(
                (mask & baseline_correct & ~greedy_correct).sum()
            )
        })

    repository_inventory = pd.DataFrame(inventory)

    assert repository_inventory["commits"].sum() == 323

    assert repository_inventory["prediction_changes"].sum() == 9

    assert repository_inventory["errors_corrected"].sum() == 8

    assert repository_inventory["errors_introduced"].sum() == 1

    # Leave one entire repository out.
    loo_weights = (
        np.arange(n_clusters)[:, None]
        != cluster_ids[None, :]
    ).astype(np.int16)

    baseline_loo = classification_metrics(
        loo_weights, y, baseline_pred
    )

    greedy_loo = classification_metrics(
        loo_weights, y, greedy_pred
    )

    influence = repository_inventory.copy()

    influence["remaining_commits"] = (
        loo_weights.sum(axis=1)
    )

    influence["baseline_f1_without_repo"] = (
        baseline_loo["f1"]
    )

    influence["greedy_f1_without_repo"] = (
        greedy_loo["f1"]
    )

    influence["delta_f1_without_repo"] = (
        greedy_loo["f1"] - baseline_loo["f1"]
    )

    influence["change_from_full_delta"] = (
        influence["delta_f1_without_repo"]
        - primary["observed_difference"]
    )

    influence["absolute_influence"] = (
        influence["change_from_full_delta"].abs()
    )

    influence = influence.sort_values(
        "absolute_influence",
        ascending=False
    )

    # Preserve exact repository draws for reproducibility.
    draw_frame = pd.DataFrame(
        multiplicities,
        columns=repos
    )

    draw_frame.insert(
        0, "replicate", np.arange(n_bootstrap)
    )

    outputs = {
        "repository_inventory.csv": repository_inventory,
        "bootstrap_replicates.csv": replicate_frame,
        "confidence_intervals.csv": intervals,
        "repository_influence.csv": influence,
        "repository_multiplicities.csv": draw_frame
    }

    for name in outputs:

        assert not (OUT / name).exists(), name

    assert not (OUT / "summary.json").exists()

    for name, frame in outputs.items():

        frame.to_csv(OUT / name, index=False)

        print("CREATED:", name, len(frame))

    summary = {
        "experiment": "E11-D1",
        "source_git_commit": protocol["source_git_commit"],
        "protocol_sha256": sha256_file(
            OUT / "protocol.json"
        ),
        "commits": 323,
        "repositories": 63,
        "bootstrap_iterations": n_bootstrap,
        "seed": 42,
        "historical_metric_parity_passed": True,
        "historical_metric_max_abs_difference":
            max_reference_difference,
        "synthetic_metric_tests_passed": True,
        "bootstrap_metric_reference_checks_passed": True,
        "budget_one_equivalence_passed": True,
        "primary_comparison": primary,
        "repositories_with_prediction_changes": int(
            (repository_inventory["prediction_changes"] > 0).sum()
        ),
        "repositories_with_corrected_errors": int(
            (repository_inventory["errors_corrected"] > 0).sum()
        ),
        "leave_one_repository_out": {
            "minimum_delta_f1": float(
                influence["delta_f1_without_repo"].min()
            ),
            "maximum_delta_f1": float(
                influence["delta_f1_without_repo"].max()
            ),
            "positive_delta_count": int(
                (influence["delta_f1_without_repo"] > 0).sum()
            ),
            "most_influential_repository": str(
                influence.iloc[0]["repo"]
            )
        },
        "runtime_seconds": time.perf_counter() - started,
        "training_performed": False,
        "inference_performed": False,
        "heldout_test_accessed": False,
        "output_fingerprints": {
            name: sha256_file(OUT / name)
            for name in outputs
        }
    }

    with (OUT / "summary.json").open(
        "x", encoding="utf-8"
    ) as handle:

        json.dump(summary, handle, indent=2)

    print("\n=== PRIMARY BOOTSTRAP RESULT ===")

    print(json.dumps(primary, indent=2))

    print("\n=== LEAVE-ONE-REPOSITORY-OUT ===")

    print(json.dumps(
        summary["leave_one_repository_out"],
        indent=2
    ))

    print("\nE11-D1 STATISTICAL ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
