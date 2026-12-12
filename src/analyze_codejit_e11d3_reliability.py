from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parents[1]

D2 = ROOT / "reports/codejit_e11d2_confounding"

OUT = ROOT / "reports/codejit_e11d3_reliability"

KEYS = ["repo", "commit_id"]

METHODS = [
    "raw",
    "sigmoid",
    "isotonic",
    "window_aware"
]

EPS = 1e-6


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def safe_logit(p):

    p = np.clip(
        np.asarray(p, dtype=float),
        EPS,
        1 - EPS
    )

    return np.log(p / (1 - p))


def features(frame, method):

    score_logit = safe_logit(
        frame["score"].to_numpy()
    )

    if method == "sigmoid":

        return score_logit.reshape(-1, 1)

    if method == "window_aware":

        return np.column_stack([
            score_logit,
            np.log1p(
                frame["windows_greedy"].to_numpy()
            )
        ])

    raise ValueError(method)


def fit_predict(train, evaluation, method):

    y = train["label"].to_numpy()

    assert len(np.unique(y)) == 2

    if method == "raw":

        return (
            evaluation["score"].to_numpy(),
            None
        )

    if method == "isotonic":

        model = IsotonicRegression(
            y_min=0,
            y_max=1,
            out_of_bounds="clip"
        )

        model.fit(
            train["score"].to_numpy(),
            y
        )

        p = model.predict(
            evaluation["score"].to_numpy()
        )

        return p, model

    if method in ["sigmoid", "window_aware"]:

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=2000
            )
        )

        model.fit(
            features(train, method),
            y
        )

        p = model.predict_proba(
            features(evaluation, method)
        )[:, 1]

        return p, model

    raise ValueError(method)


def reliability_bins(y, p, n_bins=10):

    y = np.asarray(y)

    p = np.asarray(p)

    indices = np.minimum(
        (p * n_bins).astype(int),
        n_bins - 1
    )

    rows = []

    for b in range(n_bins):

        mask = indices == b

        count = int(mask.sum())

        rows.append({
            "bin": b,
            "lower": b / n_bins,
            "upper": (b + 1) / n_bins,
            "count": count,
            "mean_probability": (
                float(p[mask].mean())
                if count else np.nan
            ),
            "observed_positive_rate": (
                float(y[mask].mean())
                if count else np.nan
            ),
            "absolute_gap": (
                float(abs(
                    p[mask].mean()
                    - y[mask].mean()
                ))
                if count else np.nan
            )
        })

    return pd.DataFrame(rows)


def evaluate(y, p):

    y = np.asarray(y, dtype=int)

    p = np.asarray(p, dtype=float)

    assert len(y) == len(p)

    assert np.isfinite(p).all()

    assert ((p >= 0) & (p <= 1)).all()

    pred = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    ).ravel()

    bins = reliability_bins(y, p)

    nonempty = bins["count"] > 0

    ece = (
        bins.loc[nonempty, "count"]
        * bins.loc[nonempty, "absolute_gap"]
    ).sum() / len(y)

    both_classes = len(np.unique(y)) == 2

    return {
        "commits": len(y),
        "positives": int(y.sum()),
        "negatives": int((y == 0).sum()),
        "brier_score": brier_score_loss(y, p),
        "log_loss": log_loss(
            y,
            np.clip(p, EPS, 1 - EPS),
            labels=[0, 1]
        ),
        "ece": float(ece),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(
            y, pred, zero_division=0
        ),
        "recall": recall_score(
            y, pred, zero_division=0
        ),
        "f1": f1_score(
            y, pred, zero_division=0
        ),
        "mcc": matthews_corrcoef(y, pred),
        "roc_auc": (
            roc_auc_score(y, p)
            if both_classes else np.nan
        ),
        "average_precision": (
            average_precision_score(y, p)
            if both_classes else np.nan
        ),
        "false_positive_rate": (
            fp / (fp + tn)
            if fp + tn else np.nan
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def selective_metrics(frame, threshold):

    y = frame["label"].to_numpy()

    p = frame["probability"].to_numpy()

    pred = (p >= 0.5).astype(int)

    confidence = np.maximum(p, 1 - p)

    accepted = confidence >= threshold

    auto_positive = accepted & (pred == 1)

    auto_negative = accepted & (pred == 0)

    review = ~accepted

    errors = accepted & (pred != y)

    fn = auto_negative & (y == 1)

    fp = auto_positive & (y == 0)

    tp = auto_positive & (y == 1)

    n = len(y)

    return {
        "confidence_threshold": threshold,
        "commits": n,
        "accepted": int(accepted.sum()),
        "abstained": int(review.sum()),
        "coverage": accepted.mean(),
        "review_rate": review.mean(),
        "selective_risk": (
            errors.sum() / accepted.sum()
            if accepted.any() else np.nan
        ),
        "accepted_errors": int(errors.sum()),
        "auto_positive": int(auto_positive.sum()),
        "auto_negative": int(auto_negative.sum()),
        "auto_false_negatives": int(fn.sum()),
        "auto_false_positives": int(fp.sum()),
        "auto_true_positives": int(tp.sum()),
        "reviewed_positives": int(
            (review & (y == 1)).sum()
        ),
        "reviewed_negatives": int(
            (review & (y == 0)).sum()
        ),
        "auto_positive_recall": (
            tp.sum() / (y == 1).sum()
            if (y == 1).any() else np.nan
        ),
        "positive_auto_clear_rate": (
            fn.sum() / (y == 1).sum()
            if (y == 1).any() else np.nan
        ),
        "negative_auto_alert_rate": (
            fp.sum() / (y == 0).sum()
            if (y == 0).any() else np.nan
        )
    }


def verify_inputs(expected_protocol_hash):

    protocol_path = OUT / "protocol.json"

    assert sha256_file(
        protocol_path
    ) == expected_protocol_hash

    protocol = json.loads(
        protocol_path.read_text()
    )

    assert protocol["experiment"] == "E11-D3"

    assert protocol["heldout_test_accessed"] is False

    assert protocol["calibration_methods"] == METHODS

    assert sha256_file(
        D2 / "artifact_inventory.json"
    ) == protocol["source_inventory_sha256"]

    for name, digest in protocol[
        "input_fingerprints"
    ].items():

        assert sha256_file(D2 / name) == digest

    path = OUT / "calibration_cohort.csv"

    assert sha256_file(path) == protocol[
        "calibration_cohort_sha256"
    ]

    frame = pd.read_csv(path)

    assert len(frame) == 323

    assert frame["repo"].nunique() == 63

    assert frame["label"].value_counts().to_dict() == {
        0: 159,
        1: 164
    }

    assert not frame.duplicated(KEYS).any()

    assert not frame.isna().any().any()

    assert frame["score"].between(0, 1).all()

    assert frame["windows_greedy"].between(1, 8).all()

    assert set(frame["fold"]) == {1, 2, 3, 4, 5}

    assert frame.groupby(
        "repo"
    )["fold"].nunique().eq(1).all()

    frozen = pd.read_csv(
        D2 / "fold_assignments.csv"
    )

    check = frame[
        KEYS + ["label", "fold"]
    ].merge(
        frozen,
        on=KEYS + ["label", "fold"],
        validate="one_to_one"
    )

    assert len(check) == 323

    print("INPUT INTEGRITY PASSED")

    return protocol, frame


def main():

    started = time.perf_counter()

    assert len(sys.argv) == 2

    protocol, frame = verify_inputs(sys.argv[1])

    output_names = [
        "oof_predictions.csv",
        "calibration_metrics.csv",
        "fold_metrics.csv",
        "fold_audit.csv",
        "calibrator_parameters.csv",
        "reliability_bins.csv",
        "selective_prediction_metrics.csv",
        "summary.json"
    ]

    for name in output_names:

        assert not (OUT / name).exists(), name

    predictions = []

    fold_metrics = []

    fold_audit = []

    parameters = []

    fit_count = 0

    for fold in protocol["evaluation"]["folds"]:

        train = frame[
            frame["fold"] != fold
        ].copy()

        evaluation = frame[
            frame["fold"] == fold
        ].copy()

        overlap = set(train["repo"]) & set(
            evaluation["repo"]
        )

        assert not overlap

        assert len(train) + len(evaluation) == 323

        assert train["label"].nunique() == 2

        assert evaluation["label"].nunique() == 2

        fold_audit.append({
            "fold": fold,
            "train_commits": len(train),
            "evaluation_commits": len(evaluation),
            "train_repositories":
                train["repo"].nunique(),
            "evaluation_repositories":
                evaluation["repo"].nunique(),
            "repository_overlap": len(overlap)
        })

        for method in METHODS:

            p, model = fit_predict(
                train,
                evaluation,
                method
            )

            assert len(p) == len(evaluation)

            assert np.isfinite(p).all()

            assert ((p >= 0) & (p <= 1)).all()

            if model is not None:

                fit_count += 1

                if method == "isotonic":

                    params = {
                        "x_thresholds":
                            model.X_thresholds_.tolist(),
                        "y_thresholds":
                            model.y_thresholds_.tolist()
                    }

                else:

                    scaler = model.named_steps[
                        "standardscaler"
                    ]

                    lr = model.named_steps[
                        "logisticregression"
                    ]

                    assert lr.classes_.tolist() == [0, 1]

                    params = {
                        "scaler_mean":
                            scaler.mean_.tolist(),
                        "scaler_scale":
                            scaler.scale_.tolist(),
                        "coefficients":
                            lr.coef_.tolist(),
                        "intercept":
                            lr.intercept_.tolist()
                    }

                parameters.append({
                    "fold": fold,
                    "method": method,
                    "parameters": json.dumps(params)
                })

            result = evaluation[
                KEYS + [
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
            ].copy()

            result["method"] = method

            result["probability"] = p

            result["prediction"] = (
                p >= 0.5
            ).astype(int)

            result["confidence"] = np.maximum(
                p, 1 - p
            )

            result["correct"] = result[
                "prediction"
            ].eq(result["label"])

            predictions.append(result)

            metrics = evaluate(
                result["label"],
                result["probability"]
            )

            fold_metrics.append({
                "fold": fold,
                "method": method,
                **metrics
            })

            print(
                f"PASS | Fold {fold} | "
                f"{method} | "
                f"Brier={metrics['brier_score']:.6f}"
            )

    oof = pd.concat(
        predictions,
        ignore_index=True
    )

    assert fit_count == 15

    assert len(oof) == 1292

    assert not oof.duplicated(
        KEYS + ["method"]
    ).any()

    assert oof.groupby(
        "method"
    ).size().eq(323).all()

    raw = oof[
        oof["method"] == "raw"
    ]

    assert np.array_equal(
        raw["score"].to_numpy(),
        raw["probability"].to_numpy()
    )

    reference = pd.read_csv(
        D2 / "primary_comparison_metrics.csv"
    )

    reference = reference[
        (reference["model"] == "transformer_greedy")
        & (reference["subset"] == "all")
    ]

    assert len(reference) == 1

    reference = reference.iloc[0]

    raw_metrics = evaluate(
        raw["label"],
        raw["probability"]
    )

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "mcc",
        "roc_auc",
        "average_precision",
        "tn", "fp", "fn", "tp"
    ]:

        assert np.isclose(
            raw_metrics[metric],
            reference[metric],
            atol=1e-10,
            rtol=0
        ), metric

    print("HISTORICAL METRIC PARITY PASSED")

    metric_rows = []

    bin_rows = []

    selective_rows = []

    for method in METHODS:

        selected = oof[
            oof["method"] == method
        ]

        for subset in protocol["subgroups"]:

            group = (
                selected
                if subset == "all"
                else selected[
                    selected["size_band"] == subset
                ]
            )

            assert len(group) > 0

            metric_rows.append({
                "method": method,
                "subset": subset,
                **evaluate(
                    group["label"],
                    group["probability"]
                )
            })

            for threshold in protocol[
                "selective_prediction"
            ]["confidence_thresholds"]:

                selective_rows.append({
                    "method": method,
                    "subset": subset,
                    **selective_metrics(
                        group,
                        threshold
                    )
                })

        bins = reliability_bins(
            selected["label"],
            selected["probability"]
        )

        bins["method"] = method

        bin_rows.append(bins)

    outputs = {
        "oof_predictions.csv": oof,

        "calibration_metrics.csv":
            pd.DataFrame(metric_rows),

        "fold_metrics.csv":
            pd.DataFrame(fold_metrics),

        "fold_audit.csv":
            pd.DataFrame(fold_audit),

        "calibrator_parameters.csv":
            pd.DataFrame(parameters),

        "reliability_bins.csv":
            pd.concat(bin_rows, ignore_index=True),

        "selective_prediction_metrics.csv":
            pd.DataFrame(selective_rows)
    }

    expected_rows = {
        "oof_predictions.csv": 1292,
        "calibration_metrics.csv": 20,
        "fold_metrics.csv": 20,
        "fold_audit.csv": 5,
        "calibrator_parameters.csv": 15,
        "reliability_bins.csv": 40,
        "selective_prediction_metrics.csv": 200
    }

    for name, table in outputs.items():

        assert len(table) == expected_rows[name]

    selective = outputs[
        "selective_prediction_metrics.csv"
    ]

    assert (
        selective["accepted"]
        + selective["abstained"]
    ).eq(selective["commits"]).all()

    assert (
        selective["auto_positive"]
        + selective["auto_negative"]
    ).eq(selective["accepted"]).all()

    assert (
        selective["auto_false_negatives"]
        + selective["auto_false_positives"]
    ).eq(selective["accepted_errors"]).all()

    for _, group in selective.groupby(
        ["method", "subset"]
    ):

        group = group.sort_values(
            "confidence_threshold"
        )

        assert (
            np.diff(group["coverage"]) <= 1e-12
        ).all()

        assert (
            np.diff(
                group["auto_false_negatives"]
            ) <= 0
        ).all()

        assert (
            np.diff(
                group["auto_false_positives"]
            ) <= 0
        ).all()

    for name, table in outputs.items():

        table.to_csv(
            OUT / name,
            index=False
        )

        print(
            "SAVED |",
            name,
            "| rows:",
            len(table)
        )

    summary = {
        "experiment": "E11-D3",
        "protocol_sha256": sys.argv[1],
        "validation_commits": 323,
        "validation_repositories": 63,
        "calibration_methods": METHODS,
        "fold_count": 5,
        "repository_overlap": 0,
        "calibrator_fits": fit_count,
        "historical_metric_parity_passed": True,
        "input_integrity_passed": True,
        "transformer_retraining": False,
        "new_transformer_inference": False,
        "threshold_optimization": False,
        "heldout_test_accessed": False,
        "output_rows": expected_rows,
        "output_fingerprints": {
            name: sha256_file(OUT / name)
            for name in outputs
        },
        "elapsed_seconds":
            time.perf_counter() - started,
        "limitations": protocol["limitations"]
    }

    with (OUT / "summary.json").open(
        "x",
        encoding="utf-8"
    ) as handle:

        json.dump(
            summary,
            handle,
            indent=2
        )

    print("\nE11-D3 ANALYSIS COMPLETED")


if __name__ == "__main__":

    main()
