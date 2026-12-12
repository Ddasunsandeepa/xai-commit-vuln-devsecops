from pathlib import Path
import hashlib
import json
import subprocess
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

D3 = ROOT / "reports/codejit_e11d3_reliability"

OUT = ROOT / "reports/codejit_e11d4_security_policy"

KEYS = ["repo", "commit_id"]

METRICS = [
    "brier_score",
    "log_loss",
    "ece",
    "f1",
    "recall",
    "false_positive_rate"
]


def sha256_file(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(chunk)

    return h.hexdigest()


def safe_div(a, b):

    return np.divide(
        a,
        b,
        out=np.full(
            np.broadcast(a, b).shape,
            np.nan,
            dtype=float
        ),
        where=np.asarray(b) != 0
    )


def verify_inputs():

    protocol_path = OUT / "protocol.json"

    lock = json.loads(
        (OUT / "execution_lock.json").read_text()
    )

    assert sha256_file(protocol_path) == (
        lock["protocol_sha256"]
    )

    assert sha256_file(
        Path(__file__)
    ) == lock["script_sha256"]

    protocol = json.loads(
        protocol_path.read_text()
    )

    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True
    ).strip()

    assert head == protocol["source_git_commit"]

    assert protocol["heldout_test_accessed"] is False

    inventory_path = D3 / "artifact_inventory.json"

    assert sha256_file(inventory_path) == (
        protocol["source_inventory_sha256"]
    )

    inventory = json.loads(
        inventory_path.read_text()
    )

    assert inventory["heldout_test_accessed"] is False

    for item in inventory["artifacts"]:

        path = ROOT / item["path"]

        assert path.is_file()

        assert path.stat().st_size == item["bytes"]

        assert sha256_file(path) == item["sha256"]

    for name, digest in protocol[
        "input_fingerprints"
    ].items():

        assert sha256_file(D3 / name) == digest

    return protocol


def load_inputs(protocol):

    cohort = pd.read_csv(
        D3 / "calibration_cohort.csv"
    ).sort_values(KEYS).reset_index(drop=True)

    oof = pd.read_csv(
        D3 / "oof_predictions.csv"
    )

    assert len(cohort) == 323

    assert cohort["repo"].nunique() == 63

    assert cohort["label"].sum() == 164

    assert not cohort.duplicated(KEYS).any()

    assert not oof.duplicated(
        KEYS + ["method"]
    ).any()

    assert not cohort.isna().any().any()

    assert not oof.isna().any().any()

    assert len(oof) == 1292

    assert set(oof["method"]) == set(
        protocol["methods"]
    )

    assert (
        cohort.groupby("repo")["fold"]
        .nunique().max() == 1
    )

    shared = [
        "label",
        "fold",
        "size_band",
        "patch_bytes",
        "candidate_windows",
        "windows_greedy",
        "partial_line_coverage_greedy",
        "complete_line_coverage_greedy",
        "score"
    ]

    frames = {}

    for method in protocol["methods"]:

        frame = (
            oof[oof["method"] == method]
            .sort_values(KEYS)
            .reset_index(drop=True)
        )

        pd.testing.assert_frame_equal(
            frame[KEYS + shared],
            cohort[KEYS + shared],
            check_exact=False,
            rtol=1e-12,
            atol=1e-12
        )

        p = frame["probability"].to_numpy()

        assert np.isfinite(p).all()

        assert ((p >= 0) & (p <= 1)).all()

        np.testing.assert_array_equal(
            frame["prediction"],
            (p >= 0.5).astype(int)
        )

        np.testing.assert_allclose(
            frame["confidence"],
            np.maximum(p, 1 - p),
            atol=1e-12,
            rtol=0
        )

        np.testing.assert_array_equal(
            frame["correct"],
            frame["prediction"] == frame["label"]
        )

        frames[method] = frame

    np.testing.assert_allclose(
        frames["raw"]["probability"],
        cohort["score_greedy"],
        atol=1e-12,
        rtol=0
    )

    partial = cohort[
        "partial_line_coverage_greedy"
    ].to_numpy()

    complete = cohort[
        "complete_line_coverage_greedy"
    ].to_numpy()

    assert ((partial >= 0) & (partial <= 1)).all()

    assert ((complete >= 0) & (complete <= 1)).all()

    assert (complete <= partial + 1e-12).all()

    assert (
        cohort["windows_greedy"] >= 1
    ).all()

    assert (
        cohort["windows_greedy"]
        == np.minimum(
            cohort["candidate_windows"], 8
        )
    ).all()

    return cohort, frames


def weighted_metrics(y, p, weights, epsilon):

    y = np.asarray(y, dtype=int)

    p = np.asarray(p, dtype=float)

    weights = np.atleast_2d(
        np.asarray(weights, dtype=float)
    )

    pred = p >= 0.5

    n = weights.sum(axis=1)

    positives = weights @ y

    negatives = weights @ (1 - y)

    tp = weights @ (pred & (y == 1))

    fp = weights @ (pred & (y == 0))

    fn = positives - tp

    clipped = np.clip(
        p, epsilon, 1 - epsilon
    )

    loss = -(
        y * np.log(clipped)
        + (1 - y) * np.log1p(-clipped)
    )

    brier = safe_div(
        weights @ ((p - y) ** 2),
        n
    )

    log_loss = safe_div(
        weights @ loss,
        n
    )

    # Equal-width ECE with p=1 in final bin.
    bins = np.minimum(
        np.floor(p * 10).astype(int),
        9
    )

    residuals = np.column_stack([
        (p - y) * (bins == b)
        for b in range(10)
    ])

    ece = safe_div(
        np.abs(weights @ residuals).sum(axis=1),
        n
    )

    return {
        "brier_score": brier,
        "log_loss": log_loss,
        "ece": ece,
        "f1": safe_div(
            2 * tp,
            2 * tp + fp + fn
        ),
        "recall": safe_div(tp, positives),
        "false_positive_rate": safe_div(
            fp, negatives
        )
    }


def bootstrap_analysis(cohort, frames, protocol):

    settings = protocol["bootstrap"]

    repos = sorted(cohort["repo"].unique())

    repo_index = {
        repo: i
        for i, repo in enumerate(repos)
    }

    codes = cohort["repo"].map(
        repo_index
    ).to_numpy()

    n_repos = len(repos)

    rng = np.random.default_rng(
        settings["seed"]
    )

    # Each replicate draws 63 repositories
    # with replacement. Multiplicity becomes
    # the weight of every commit in that repo.
    cluster_weights = rng.multinomial(
        n_repos,
        np.full(n_repos, 1 / n_repos),
        size=settings["replicates"]
    )

    assert (
        cluster_weights.sum(axis=1) == n_repos
    ).all()

    weights = cluster_weights[:, codes]

    y = cohort["label"].to_numpy()

    observed = {}

    boot = {}

    for method, frame in frames.items():

        p = frame["probability"].to_numpy()

        observed[method] = weighted_metrics(
            y,
            p,
            np.ones(len(y)),
            settings["log_loss_epsilon"]
        )

        boot[method] = weighted_metrics(
            y,
            p,
            weights,
            settings["log_loss_epsilon"]
        )

    rows = []

    replicate_rows = []

    for method in frames:

        if method == "raw":
            continue

        for metric in METRICS:

            # All differences use method minus raw.
            delta = (
                boot[method][metric]
                - boot["raw"][metric]
            )

            valid = np.isfinite(delta)

            values = delta[valid]

            assert len(values) > 0

            point = float(
                observed[method][metric][0]
                - observed["raw"][metric][0]
            )

            lower, upper = np.quantile(
                values,
                [0.025, 0.975]
            )

            lower_better = metric in {
                "brier_score",
                "log_loss",
                "ece",
                "false_positive_rate"
            }

            rows.append({
                "method": method,
                "reference": "raw",
                "metric": metric,
                "raw_value": float(
                    observed["raw"][metric][0]
                ),
                "method_value": float(
                    observed[method][metric][0]
                ),
                "difference": point,
                "ci_lower": float(lower),
                "ci_upper": float(upper),
                "valid_replicates": int(valid.sum()),
                "invalid_replicates": int(
                    (~valid).sum()
                ),
                "lower_is_better": lower_better,
                "ci_excludes_zero": bool(
                    lower > 0 or upper < 0
                ),
                "interval_supports_improvement": bool(
                    upper < 0 if lower_better
                    else lower > 0
                )
            })

            for i, value in enumerate(delta):

                replicate_rows.append({
                    "method": method,
                    "metric": metric,
                    "replicate": i + 1,
                    "difference": value
                })

    return (
        pd.DataFrame(rows),
        pd.DataFrame(replicate_rows),
        observed
    )


def fractional_acceptance(confidence, target):

    confidence = np.round(
        np.asarray(confidence, dtype=float),
        12
    )

    n = len(confidence)

    assert 0 <= target <= n

    if target == 0:

        return np.zeros(n), np.nan, 0, 0.0

    boundary = np.sort(
        confidence
    )[::-1][target - 1]

    above = confidence > boundary

    tied = confidence == boundary

    remaining = target - int(above.sum())

    fraction = remaining / int(tied.sum())

    weights = above.astype(float)

    weights[tied] = fraction

    assert 0 <= fraction <= 1

    assert np.isclose(
        weights.sum(),
        target,
        atol=1e-10
    )

    return (
        weights,
        float(boundary),
        int(tied.sum()),
        float(fraction)
    )


def coverage_matched(frames, protocol):

    rows = []

    for method, frame in frames.items():

        y = frame["label"].to_numpy()

        pred = frame["prediction"].to_numpy()

        confidence = frame["confidence"].to_numpy()

        n = len(frame)

        for coverage in protocol[
            "coverage_matched"
        ]["target_coverages"]:

            target = int(
                np.floor(n * coverage + 0.5)
            )

            weights, boundary, ties, fraction = (
                fractional_acceptance(
                    confidence,
                    target
                )
            )

            errors = float(
                weights @ (pred != y)
            )

            fn = float(
                weights @ (
                    (pred == 0) & (y == 1)
                )
            )

            fp = float(
                weights @ (
                    (pred == 1) & (y == 0)
                )
            )

            assert np.isclose(errors, fn + fp)

            rows.append({
                "method": method,
                "target_coverage": coverage,
                "accepted": target,
                "reviewed": n - target,
                "actual_coverage": target / n,
                "review_rate": 1 - target / n,
                "confidence_boundary": boundary,
                "boundary_tie_count": ties,
                "boundary_acceptance_fraction": fraction,
                "expected_errors": errors,
                "selective_risk": errors / target,
                "expected_false_negatives": fn,
                "expected_false_positives": fp,
                "positive_low_risk_rate": (
                    fn / int(y.sum())
                ),
                "negative_alert_rate": (
                    fp / int((y == 0).sum())
                )
            })

    return pd.DataFrame(rows)


def policy_metrics(y, low, alert):

    assert not np.any(low & alert)

    review = ~(low | alert)

    n = len(y)

    pos = y == 1

    neg = y == 0

    fn = int((low & pos).sum())

    fp = int((alert & neg).sum())

    tp = int((alert & pos).sum())

    tn = int((low & neg).sum())

    reviewed_pos = int((review & pos).sum())

    reviewed_neg = int((review & neg).sum())

    low_n = int(low.sum())

    alert_n = int(alert.sum())

    review_n = int(review.sum())

    assert low_n + alert_n + review_n == n

    assert fn + tp + reviewed_pos == int(pos.sum())

    assert fp + tn + reviewed_neg == int(neg.sum())

    def ratio(a, b):

        return a / b if b else np.nan

    return {
        "commits": n,
        "positives": int(pos.sum()),
        "negatives": int(neg.sum()),
        "low_risk_advisories": low_n,
        "elevated_risk_alerts": alert_n,
        "human_review": review_n,
        "review_rate": review_n / n,
        "automated_coverage": (
            (low_n + alert_n) / n
        ),
        "positive_low_risk": fn,
        "negative_alerts": fp,
        "positive_alerts": tp,
        "negative_low_risk": tn,
        "reviewed_positives": reviewed_pos,
        "reviewed_negatives": reviewed_neg,
        "positive_low_risk_rate": ratio(
            fn, int(pos.sum())
        ),
        "negative_alert_rate": ratio(
            fp, int(neg.sum())
        ),
        "positive_review_or_alert_rate": ratio(
            tp + reviewed_pos,
            int(pos.sum())
        ),
        "alert_precision": ratio(tp, alert_n),
        "low_risk_error_rate": ratio(fn, low_n),
        "automated_selective_risk": ratio(
            fn + fp,
            low_n + alert_n
        )
    }


def security_policies(frames, protocol):

    settings = protocol["security_policy"]

    rows = []

    visibility_options = [
        ("none", 0.0)
    ]

    for feature in [
        settings["primary_visibility_feature"],
        settings["sensitivity_visibility_feature"]
    ]:

        for threshold in settings[
            "visibility_thresholds"
        ]:

            visibility_options.append(
                (feature, threshold)
            )

    for method, frame in frames.items():

        p = frame["probability"].to_numpy()

        y = frame["label"].to_numpy()

        for low_threshold in settings[
            "low_thresholds"
        ]:

            for high_threshold in settings[
                "high_thresholds"
            ]:

                assert low_threshold < high_threshold

                score_low = p <= low_threshold

                alert = p >= high_threshold

                for feature, visibility in (
                    visibility_options
                ):

                    if feature == "none":

                        low = score_low.copy()

                    else:

                        low = score_low & (
                            frame[feature].to_numpy()
                            >= visibility
                        )

                    redirected = score_low & ~low

                    assert not np.any(
                        low & ~score_low
                    )

                    for subset in protocol[
                        "subgroups"
                    ]:

                        mask = (
                            np.ones(len(y), dtype=bool)
                            if subset == "all"
                            else (
                                frame["size_band"]
                                .to_numpy() == subset
                            )
                        )

                        assert mask.any()

                        result = policy_metrics(
                            y[mask],
                            low[mask],
                            alert[mask]
                        )

                        rows.append({
                            "method": method,
                            "subset": subset,
                            "low_threshold": low_threshold,
                            "high_threshold": high_threshold,
                            "visibility_feature": feature,
                            "minimum_visibility": visibility,
                            "redirected_to_review": int(
                                (redirected & mask).sum()
                            ),
                            "redirected_positives": int(
                                (
                                    redirected
                                    & mask
                                    & (y == 1)
                                ).sum()
                            ),
                            "redirected_negatives": int(
                                (
                                    redirected
                                    & mask
                                    & (y == 0)
                                ).sum()
                            ),
                            **result
                        })

    return pd.DataFrame(rows)


def compare_visibility(policies):

    keys = [
        "method",
        "subset",
        "low_threshold",
        "high_threshold"
    ]

    baseline = policies[
        policies["visibility_feature"] == "none"
    ]

    gated = policies[
        policies["visibility_feature"] != "none"
    ]

    joined = gated.merge(
        baseline,
        on=keys,
        suffixes=("_gated", "_baseline"),
        validate="many_to_one"
    )

    out = joined[keys].copy()

    out["visibility_feature"] = joined[
        "visibility_feature_gated"
    ]

    out["minimum_visibility"] = joined[
        "minimum_visibility_gated"
    ]

    out["additional_reviews"] = (
        joined["human_review_gated"]
        - joined["human_review_baseline"]
    )

    out["positive_low_risk_prevented"] = (
        joined["positive_low_risk_baseline"]
        - joined["positive_low_risk_gated"]
    )

    out["negative_low_risk_redirected"] = (
        joined["negative_low_risk_baseline"]
        - joined["negative_low_risk_gated"]
    )

    out["alert_count_change"] = (
        joined["elevated_risk_alerts_gated"]
        - joined["elevated_risk_alerts_baseline"]
    )

    out["review_rate_change"] = (
        joined["review_rate_gated"]
        - joined["review_rate_baseline"]
    )

    out["positive_low_risk_rate_change"] = (
        joined["positive_low_risk_rate_gated"]
        - joined["positive_low_risk_rate_baseline"]
    )

    assert (out["additional_reviews"] >= 0).all()

    assert (
        out["positive_low_risk_prevented"] >= 0
    ).all()

    assert (
        out["negative_low_risk_redirected"] >= 0
    ).all()

    assert (out["alert_count_change"] == 0).all()

    np.testing.assert_array_equal(
        out["additional_reviews"],
        out["positive_low_risk_prevented"]
        + out["negative_low_risk_redirected"]
    )

    np.testing.assert_array_equal(
        out["additional_reviews"],
        joined["redirected_to_review_gated"]
    )

    return out


def verify_historical_metrics(observed):

    historical = pd.read_csv(
        D3 / "calibration_metrics.csv"
    )

    historical = historical[
        historical["subset"] == "all"
    ].set_index("method")

    rows = []

    for method, values in observed.items():

        for metric in METRICS:

            actual = float(values[metric][0])

            expected = float(
                historical.loc[method, metric]
            )

            difference = abs(actual - expected)

            assert difference <= 1e-8, (
                method,
                metric,
                actual,
                expected,
                difference
            )

            rows.append({
                "method": method,
                "metric": metric,
                "observed": actual,
                "historical": expected,
                "absolute_difference": difference
            })

    return pd.DataFrame(rows)


def self_tests():

    w, boundary, ties, fraction = (
        fractional_acceptance(
            [0.9, 0.8, 0.8, 0.6],
            2
        )
    )

    np.testing.assert_allclose(
        w,
        [1.0, 0.5, 0.5, 0.0]
    )

    assert ties == 2

    assert fraction == 0.5

    assert boundary == 0.8

    w, _, _, _ = fractional_acceptance(
        [0.7, 0.7, 0.7, 0.7],
        1
    )

    np.testing.assert_allclose(
        w,
        [0.25] * 4
    )

    y = np.array([0, 1, 0, 1])

    p = np.array([0.1, 0.9, 0.8, 0.2])

    result = weighted_metrics(
        y, p, np.ones(4), 1e-6
    )

    assert np.isclose(result["f1"][0], 0.5)

    assert np.isclose(result["recall"][0], 0.5)

    assert np.isclose(
        result["false_positive_rate"][0],
        0.5
    )

    assert np.isclose(
        result["brier_score"][0],
        0.325
    )

    result = policy_metrics(
        y,
        np.array([True, False, False, True]),
        np.array([False, True, False, False])
    )

    assert result["positive_low_risk"] == 1

    assert result["positive_alerts"] == 1

    assert result["human_review"] == 1

    assert result["positive_low_risk_rate"] == 0.5

    print("PASS | synthetic self-tests")


def main():

    start = time.perf_counter()

    protocol = verify_inputs()

    self_tests()

    cohort, frames = load_inputs(protocol)

    print("PASS | verified development cohort")

    bootstrap, replicates, observed = (
        bootstrap_analysis(
            cohort, frames, protocol
        )
    )

    parity = verify_historical_metrics(observed)

    print("PASS | historical metric parity")

    matched = coverage_matched(
        frames, protocol
    )

    policies = security_policies(
        frames, protocol
    )

    comparisons = compare_visibility(policies)

    assert len(bootstrap) == 18

    assert len(replicates) == 180000

    assert len(parity) == 24

    assert len(matched) == 44

    assert len(policies) == 14080

    assert len(comparisons) == 12800

    outputs = {

        "bootstrap_intervals.csv": bootstrap,

        "bootstrap_replicates.csv": replicates,

        "historical_metric_parity.csv": parity,

        "coverage_matched_metrics.csv": matched,

        "security_policy_metrics.csv": policies,

        "visibility_gate_comparison.csv": comparisons
    }

    for name in [*outputs, "summary.json"]:

        assert not (OUT / name).exists()

    for name, frame in outputs.items():

        frame.to_csv(
            OUT / name,
            index=False,
            mode="x"
        )

        print(
            "SAVED |",
            name,
            "| rows:", len(frame)
        )

    summary = {
        "experiment": "E11-D4",
        "source_git_commit": (
            protocol["source_git_commit"]
        ),
        "validation_commits": 323,
        "validation_repositories": 63,
        "input_integrity_passed": True,
        "synthetic_self_tests_passed": True,
        "historical_metric_parity_passed": True,
        "bootstrap_replicates": 10000,
        "bootstrap_conditional_on_fixed_oof": True,
        "coverage_matching_passed": True,
        "visibility_policy_invariants_passed": True,
        "threshold_optimization": False,
        "deployment_policy_selected": False,
        "new_transformer_inference": False,
        "transformer_retraining": False,
        "heldout_test_accessed": False,
        "output_rows": {
            name: len(frame)
            for name, frame in outputs.items()
        },
        "output_fingerprints": {
            name: sha256_file(OUT / name)
            for name in outputs
        },
        "elapsed_seconds": (
            time.perf_counter() - start
        )
    }

    with (OUT / "summary.json").open(
        "x",
        encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))

    print("\nE11-D4 ANALYSIS COMPLETED")


if __name__ == "__main__":

    main()
