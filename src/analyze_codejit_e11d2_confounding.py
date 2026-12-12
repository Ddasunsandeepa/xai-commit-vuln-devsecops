"""E11-D2: Structural confounding and aggregation diagnostics."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[1]

VAL = ROOT / "reports/codejit_train_val_v3/val_manifest.csv"

C4 = ROOT / "reports/codejit_e11c4_selection_inference"

KEYS = ["repo", "commit_id"]

BUDGETS = [1, 2, 4, 8, 16, 32, 64]

SIZE_BANDS = [
    "<=8 KiB",
    "8-32 KiB",
    "32-128 KiB",
    ">128 KiB",
]

EXPECTED_PROTOCOL = (
    "13150f8a328b52ab6bcc1468b1763a459"
    "abeebe56f50b13e0e0e9ee56ca52774"
)

EXPECTED_LOCK = (
    "2a6d3b75cb6d15ff401b19e07561498de"
    "ee7b2d862ea2448c6a91fa0b941fe1d"
)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def verify_inputs(out):

    assert sha256_file(
        out / "protocol.json"
    ) == EXPECTED_PROTOCOL

    assert sha256_file(
        out / "pre_fit_lock.json"
    ) == EXPECTED_LOCK

    protocol = read_json(
        out / "protocol.json"
    )

    lock = read_json(
        out / "pre_fit_lock.json"
    )

    assert protocol["experiment"] == "E11-D2"

    assert protocol["heldout_test_accessed"] is False

    assert lock["classifiers_fitted"] is False

    assert lock["heldout_test_accessed"] is False

    assert len(lock["artifacts"]) == 7

    for item in lock["artifacts"]:

        path = out / item["path"]

        assert path.is_file()

        assert path.stat().st_size == item["bytes"]

        assert sha256_file(path) == item["sha256"]

    assert sha256_file(VAL) == (
        protocol["validation_manifest_sha256"]
    )

    assert sha256_file(
        C4 / "commit_predictions.csv"
    ) == protocol["source_predictions_sha256"]

    assert protocol[
        "cross_validation"
    ]["selected_seed"] == 98

    return protocol


def calculate_metrics(y, score, prediction=None):

    y = np.asarray(y, dtype=int)

    score = np.asarray(score, dtype=float)

    assert len(y) == len(score)

    assert len(y) > 0

    assert np.isfinite(score).all()

    assert ((score >= 0) & (score <= 1)).all()

    if prediction is None:

        prediction = (score >= 0.5).astype(int)

    else:

        prediction = np.asarray(
            prediction,
            dtype=int
        )

    tn, fp, fn, tp = confusion_matrix(
        y,
        prediction,
        labels=[0, 1]
    ).ravel()

    both_classes = len(np.unique(y)) == 2

    return {
        "commits": len(y),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "accuracy": float(
            accuracy_score(y, prediction)
        ),
        "precision": float(
            precision_score(
                y,
                prediction,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y,
                prediction,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y,
                prediction,
                zero_division=0
            )
        ),
        "mcc": float(
            matthews_corrcoef(y, prediction)
        ),
        "roc_auc": (
            float(roc_auc_score(y, score))
            if both_classes else np.nan
        ),
        "average_precision": (
            float(average_precision_score(y, score))
            if both_classes else np.nan
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def load_cohort(out):

    manifest = pd.read_csv(VAL)

    cohort = pd.read_csv(
        out / "structural_cohort.csv"
    )

    folds = pd.read_csv(
        out / "fold_assignments.csv"
    )

    predictions = pd.read_csv(
        C4 / "commit_predictions.csv"
    )

    assert len(manifest) == 323

    assert manifest["repo"].nunique() == 63

    assert set(manifest["subset"]).issubset(
        {"val", "validation"}
    )

    assert len(cohort) == 323

    assert not cohort.duplicated(KEYS).any()

    assert cohort["label"].value_counts().to_dict() == {
        1: 164,
        0: 159,
    }

    alignment = manifest[
        KEYS + ["label", "patch_bytes"]
    ].merge(
        cohort[KEYS + ["label", "patch_bytes"]],
        on=KEYS,
        how="outer",
        suffixes=("_manifest", "_cohort"),
        indicator=True,
        validate="one_to_one",
    )

    assert alignment["_merge"].eq("both").all()

    for col in ["label", "patch_bytes"]:

        assert alignment[
            col + "_manifest"
        ].eq(
            alignment[col + "_cohort"]
        ).all()

    fold_check = cohort[
        KEYS + ["label", "fold"]
    ].merge(
        folds,
        on=KEYS,
        how="outer",
        suffixes=("_cohort", "_frozen"),
        indicator=True,
        validate="one_to_one",
    )

    assert fold_check["_merge"].eq("both").all()

    for col in ["label", "fold"]:

        assert fold_check[
            col + "_cohort"
        ].eq(
            fold_check[col + "_frozen"]
        ).all()

    assert cohort.groupby(
        "repo"
    )["fold"].nunique().eq(1).all()

    assert set(cohort["fold"]) == {1, 2, 3, 4, 5}

    assert np.allclose(
        cohort["log_patch_bytes"],
        np.log1p(cohort["patch_bytes"]),
        atol=1e-12,
        rtol=0,
    )

    assert np.allclose(
        cohort["log_candidate_windows"],
        np.log1p(cohort["candidate_windows"]),
        atol=1e-12,
        rtol=0,
    )

    assert len(predictions) == 40698

    assert not predictions.duplicated(
        KEYS + ["method", "budget", "aggregation"]
    ).any()

    counts = predictions.groupby(
        ["method", "budget", "aggregation"]
    ).size()

    assert len(counts) == 126

    assert counts.eq(323).all()

    assert predictions["score"].between(0, 1).all()

    assert predictions["prediction"].eq(
        (predictions["score"] >= 0.5).astype(int)
    ).all()

    aligned = predictions.merge(
        cohort[KEYS + ["label", "patch_bytes"]],
        on=KEYS,
        how="left",
        suffixes=("_prediction", "_cohort"),
        indicator=True,
        validate="many_to_one",
    )

    assert aligned["_merge"].eq("both").all()

    for col in ["label", "patch_bytes"]:

        assert aligned[
            col + "_prediction"
        ].eq(
            aligned[col + "_cohort"]
        ).all()

    return cohort, predictions


def build_model(name, spec):

    if name.endswith("_lr"):

        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=spec["C"],
                solver=spec["solver"],
                max_iter=spec["max_iter"],
            ),
        )

    if name == "structural_random_forest":

        return RandomForestClassifier(
            n_estimators=spec["n_estimators"],
            max_depth=spec["max_depth"],
            min_samples_leaf=spec["min_samples_leaf"],
            random_state=spec["random_state"],
            n_jobs=1,
        )

    raise ValueError(name)


def fit_structural_baselines(cohort, protocol):

    prediction_frames = []

    fold_records = []

    coefficient_records = []

    for name, spec in protocol[
        "baseline_models"
    ].items():

        for fold in range(1, 6):

            train = cohort[
                cohort["fold"] != fold
            ].copy()

            evaluation = cohort[
                cohort["fold"] == fold
            ].copy()

            assert set(train["repo"]).isdisjoint(
                set(evaluation["repo"])
            )

            assert set(train["label"]) == {0, 1}

            assert set(evaluation["label"]) == {0, 1}

            if name == "always_positive":

                scores = np.ones(
                    len(evaluation),
                    dtype=float
                )

            else:

                features = spec["features"]

                model = build_model(name, spec)

                model.fit(
                    train[features],
                    train["label"]
                )

                assert list(model.classes_) == [0, 1]

                scores = model.predict_proba(
                    evaluation[features]
                )[:, 1]

                if name.endswith("_lr"):

                    coefficients = model.named_steps[
                        "logisticregression"
                    ].coef_[0]

                    for feature, value in zip(
                        features,
                        coefficients
                    ):

                        coefficient_records.append({
                            "model": name,
                            "fold": fold,
                            "feature": feature,
                            "standardized_coefficient": float(value),
                        })

            frame = evaluation[
                KEYS + ["label", "fold", "size_band"]
            ].copy()

            frame["model"] = name

            frame["score"] = scores

            frame["prediction"] = (
                scores >= 0.5
            ).astype(int)

            prediction_frames.append(frame)

            fold_records.append({
                "model": name,
                "fold": fold,
                **calculate_metrics(
                    frame["label"],
                    frame["score"],
                    frame["prediction"],
                ),
            })

        print("COMPLETED |", name, flush=True)

    oof = pd.concat(
        prediction_frames,
        ignore_index=True
    )

    assert len(oof) == 323 * 5

    assert not oof.duplicated(
        KEYS + ["model"]
    ).any()

    assert oof.groupby(
        "model"
    ).size().eq(323).all()

    pooled = []

    for name, group in oof.groupby("model"):

        pooled.append({
            "model": name,
            **calculate_metrics(
                group["label"],
                group["score"],
                group["prediction"],
            ),
        })

    return (
        oof,
        pd.DataFrame(pooled),
        pd.DataFrame(fold_records),
        pd.DataFrame(coefficient_records),
    )


def primary_transformer_comparison(
    cohort,
    predictions,
    protocol,
    oof,
):

    primary = protocol[
        "primary_transformer_comparison"
    ]

    selected = predictions[
        (predictions["budget"] == primary["budget"])
        & (
            predictions["aggregation"]
            == primary["aggregation"]
        )
    ].copy()

    assert len(selected) == 323 * 6

    selected = selected.merge(
        cohort[KEYS + ["size_band", "fold"]],
        on=KEYS,
        validate="many_to_one",
    )

    selected["model"] = (
        "transformer_" + selected["method"]
    )

    common = KEYS + [
        "label",
        "fold",
        "size_band",
        "model",
        "score",
        "prediction",
    ]

    combined = pd.concat(
        [
            oof[common],
            selected[common],
        ],
        ignore_index=True,
    )

    records = []

    for name, group in combined.groupby("model"):

        records.append({
            "model": name,
            "subset": "all",
            **calculate_metrics(
                group["label"],
                group["score"],
                group["prediction"],
            ),
        })

        for band in SIZE_BANDS:

            subset = group[
                group["size_band"] == band
            ]

            assert len(subset) > 0

            records.append({
                "model": name,
                "subset": band,
                **calculate_metrics(
                    subset["label"],
                    subset["score"],
                    subset["prediction"],
                ),
            })

    return combined, pd.DataFrame(records)


def paired_size_analysis(cohort, predictions):

    selected = predictions[
        (predictions["budget"] == 8)
        & (predictions["aggregation"] == "max")
    ]

    columns = KEYS + [
        "label",
        "score",
        "prediction",
        "windows",
        "selected_input_tokens",
        "partial_line_coverage",
        "complete_line_coverage",
    ]

    greedy = selected[
        selected["method"] == "greedy"
    ][columns]

    contiguous = selected[
        selected["method"] == "contiguous"
    ][columns]

    paired = greedy.merge(
        contiguous,
        on=KEYS,
        suffixes=("_greedy", "_contiguous"),
        validate="one_to_one",
    )

    assert len(paired) == 323

    assert paired["label_greedy"].eq(
        paired["label_contiguous"]
    ).all()

    assert paired["windows_greedy"].eq(
        paired["windows_contiguous"]
    ).all()

    paired = paired.merge(
        cohort[KEYS + [
            "size_band",
            "patch_bytes",
            "candidate_windows",
        ]],
        on=KEYS,
        validate="one_to_one",
    )

    paired["label"] = paired["label_greedy"]

    for col in [
        "score",
        "partial_line_coverage",
        "complete_line_coverage",
        "selected_input_tokens",
    ]:

        paired[col + "_delta"] = (
            paired[col + "_greedy"]
            - paired[col + "_contiguous"]
        )

    records = []

    subsets = [("all", paired)]

    subsets += [
        (
            band,
            paired[paired["size_band"] == band]
        )
        for band in SIZE_BANDS
    ]

    for name, group in subsets:

        y = group["label"]

        g = group["prediction_greedy"]

        c = group["prediction_contiguous"]

        gm = calculate_metrics(
            y,
            group["score_greedy"],
            g,
        )

        cm = calculate_metrics(
            y,
            group["score_contiguous"],
            c,
        )

        records.append({
            "subset": name,
            "commits": len(group),
            "positives": int(y.sum()),
            "negatives": int(len(y) - y.sum()),
            "greedy_f1": gm["f1"],
            "contiguous_f1": cm["f1"],
            "f1_delta": gm["f1"] - cm["f1"],
            "greedy_roc_auc": gm["roc_auc"],
            "contiguous_roc_auc": cm["roc_auc"],
            "mean_partial_line_coverage_delta": float(
                group["partial_line_coverage_delta"].mean()
            ),
            "mean_complete_line_coverage_delta": float(
                group["complete_line_coverage_delta"].mean()
            ),
            "mean_score_delta": float(
                group["score_delta"].mean()
            ),
            "mean_input_token_delta": float(
                group["selected_input_tokens_delta"].mean()
            ),
            "false_negatives_recovered": int(
                ((y == 1) & (c == 0) & (g == 1)).sum()
            ),
            "true_positives_lost": int(
                ((y == 1) & (c == 1) & (g == 0)).sum()
            ),
            "false_positives_corrected": int(
                ((y == 0) & (c == 1) & (g == 0)).sum()
            ),
            "false_positives_introduced": int(
                ((y == 0) & (c == 0) & (g == 1)).sum()
            ),
        })

    return paired, pd.DataFrame(records)


def safe_spearman(x, y):

    if len(x) < 3:

        return np.nan

    if pd.Series(x).nunique() < 2:

        return np.nan

    if pd.Series(y).nunique() < 2:

        return np.nan

    return float(spearmanr(x, y).statistic)


def aggregation_diagnostics(predictions):

    records = []

    association_records = []

    for (method, aggregation), group in (
        predictions.groupby(["method", "aggregation"])
    ):

        baseline = group[
            group["budget"] == 1
        ][KEYS + ["label", "score", "prediction"]]

        baseline = baseline.rename(columns={
            "label": "baseline_label",
            "score": "baseline_score",
            "prediction": "baseline_prediction",
        })

        assert len(baseline) == 323

        for budget in BUDGETS:

            current = group[
                group["budget"] == budget
            ].merge(
                baseline,
                on=KEYS,
                validate="one_to_one",
            )

            assert len(current) == 323

            assert current["label"].eq(
                current["baseline_label"]
            ).all()

            current["score_delta"] = (
                current["score"]
                - current["baseline_score"]
            )

            for label in [0, 1]:

                subset = current[
                    current["label"] == label
                ]

                pred = subset["prediction"]

                base = subset["baseline_prediction"]

                records.append({
                    "method": method,
                    "aggregation": aggregation,
                    "budget": budget,
                    "label": label,
                    "commits": len(subset),
                    "mean_windows": float(
                        subset["windows"].mean()
                    ),
                    "mean_score": float(
                        subset["score"].mean()
                    ),
                    "median_score": float(
                        subset["score"].median()
                    ),
                    "mean_score_delta": float(
                        subset["score_delta"].mean()
                    ),
                    "median_score_delta": float(
                        subset["score_delta"].median()
                    ),
                    "positive_prediction_rate": float(
                        pred.mean()
                    ),
                    "negative_to_positive": int(
                        ((base == 0) & (pred == 1)).sum()
                    ),
                    "positive_to_negative": int(
                        ((base == 1) & (pred == 0)).sum()
                    ),
                })

                association_records.append({
                    "method": method,
                    "aggregation": aggregation,
                    "budget": budget,
                    "label": label,
                    "commits": len(subset),
                    "score_patch_bytes_rho": safe_spearman(
                        subset["score"],
                        subset["patch_bytes"],
                    ),
                    "score_candidate_windows_rho": safe_spearman(
                        subset["score"],
                        subset["candidate_windows"],
                    ),
                    "score_actual_windows_rho": safe_spearman(
                        subset["score"],
                        subset["windows"],
                    ),
                    "score_delta_actual_windows_rho": safe_spearman(
                        subset["score_delta"],
                        subset["windows"],
                    ),
                })

    diagnostics = pd.DataFrame(records)

    associations = pd.DataFrame(
        association_records
    )

    assert len(diagnostics) == 252

    assert len(associations) == 252

    return diagnostics, associations


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    out = args.output.resolve()

    assert out.parent == (
        ROOT / "reports"
    ).resolve()

    start = time.perf_counter()

    protocol = verify_inputs(out)

    output_names = [
        "structural_oof_predictions.csv",
        "structural_baseline_metrics.csv",
        "structural_fold_metrics.csv",
        "logistic_coefficients.csv",
        "primary_comparison_predictions.csv",
        "primary_comparison_metrics.csv",
        "paired_size_predictions.csv",
        "paired_size_metrics.csv",
        "aggregation_diagnostics.csv",
        "score_structure_associations.csv",
        "summary.json",
    ]

    for name in output_names:

        assert not (out / name).exists(), name

    cohort, predictions = load_cohort(out)

    print("INPUT VERIFICATION PASSED")

    oof, pooled, folds, coefficients = (
        fit_structural_baselines(
            cohort,
            protocol
        )
    )

    combined, comparison = (
        primary_transformer_comparison(
            cohort,
            predictions,
            protocol,
            oof,
        )
    )

    paired, paired_metrics = (
        paired_size_analysis(
            cohort,
            predictions,
        )
    )

    diagnostics, associations = (
        aggregation_diagnostics(predictions)
    )

    assert len(pooled) == 5

    assert len(folds) == 25

    assert len(coefficients) == 20

    assert len(combined) == 3553

    assert len(comparison) == 55

    assert len(paired_metrics) == 5

    # Check historical transformer metrics.

    historical = pd.read_csv(
        C4 / "budget_metrics.csv"
    )

    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "mcc",
        "roc_auc",
        "average_precision",
        "tn",
        "fp",
        "fn",
        "tp",
    ]

    for method in predictions["method"].unique():

        reference = historical[
            (historical["method"] == method)
            & (historical["budget"] == 8)
            & (historical["aggregation"] == "max")
            & (historical["subset"] == "all")
        ]

        observed = comparison[
            (
                comparison["model"]
                == "transformer_" + method
            )
            & (comparison["subset"] == "all")
        ]

        assert len(reference) == len(observed) == 1

        for metric in metric_columns:

            assert np.isclose(
                float(reference.iloc[0][metric]),
                float(observed.iloc[0][metric]),
                atol=1e-10,
                rtol=0,
            ), (method, metric)

    print("HISTORICAL METRIC PARITY PASSED")

    outputs = {
        "structural_oof_predictions.csv": oof,
        "structural_baseline_metrics.csv": pooled,
        "structural_fold_metrics.csv": folds,
        "logistic_coefficients.csv": coefficients,
        "primary_comparison_predictions.csv": combined,
        "primary_comparison_metrics.csv": comparison,
        "paired_size_predictions.csv": paired,
        "paired_size_metrics.csv": paired_metrics,
        "aggregation_diagnostics.csv": diagnostics,
        "score_structure_associations.csv": associations,
    }

    for name, frame in outputs.items():

        frame.to_csv(
            out / name,
            index=False,
        )

        print(
            "SAVED |",
            name,
            "| rows:",
            len(frame),
            flush=True,
        )

    summary = {
        "experiment": "E11-D2",
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip(),
        "validation_commits": 323,
        "validation_repositories": 63,
        "fold_seed": 98,
        "fold_count": 5,
        "repository_overlap": 0,
        "pre_fit_lock_verified": True,
        "historical_metric_parity_passed": True,
        "lightweight_classifier_fitting_performed": True,
        "lightweight_model_fits": 20,
        "transformer_retraining": False,
        "new_transformer_inference": False,
        "heldout_test_accessed": False,
        "hyperparameter_search": False,
        "output_rows": {
            name: len(frame)
            for name, frame in outputs.items()
        },
        "output_fingerprints": {
            name: sha256_file(out / name)
            for name in outputs
        },
        "elapsed_seconds": time.perf_counter() - start,
        "limitations": [
            "Development validation cohort only",
            "Structural baselines are diagnostic",
            "Out-of-fold evaluation uses frozen grouped folds",
            "Transformer configurations previously studied on validation",
            "Structural associations do not establish causal shortcuts",
            "Size subgroup metrics may be unstable for rare classes",
            "Aggregation comparisons do not isolate window count causally",
            "Spearman associations are descriptive",
            "No production prevalence or calibration claims",
        ],
    }

    with (out / "summary.json").open(
        "x",
        encoding="utf-8"
    ) as handle:

        json.dump(
            summary,
            handle,
            indent=2,
            allow_nan=False,
        )

    print("\nE11-D2 ANALYSIS COMPLETED")

    print("Lightweight classifier fits: 20")
    print("Transformer retraining: False")
    print("New transformer inference: False")
    print("Held-out access: False")

    print(
        "Elapsed seconds:",
        round(summary["elapsed_seconds"], 3)
    )


if __name__ == "__main__":

    main()
