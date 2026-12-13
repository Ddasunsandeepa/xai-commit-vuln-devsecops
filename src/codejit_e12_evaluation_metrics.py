
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
    log_loss
)


def evaluate_binary(y, p, threshold=0.5):

    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)

    assert y.ndim == 1
    assert p.ndim == 1
    assert len(y) == len(p)
    assert len(y) > 0

    assert np.isin(y, [0, 1]).all()
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()
    assert 0 <= threshold <= 1

    y = y.astype(np.int64)
    pred = (p >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    both_classes = len(np.unique(y)) == 2

    clipped = np.clip(p, 1e-6, 1 - 1e-6)

    bins = np.minimum(
        np.floor(p * 10).astype(int),
        9
    )

    ece = 0.0

    for index in range(10):

        mask = bins == index

        if mask.any():

            ece += (
                mask.mean()
                * abs(y[mask].mean() - p[mask].mean())
            )

    return {
        "commits": int(len(y)),
        "positives": int(y.sum()),
        "negatives": int((y == 0).sum()),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(
            precision_score(y, pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y, pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y, pred, zero_division=0)
        ),
        "mcc": float(matthews_corrcoef(y, pred)),
        "roc_auc": (
            float(roc_auc_score(y, p))
            if both_classes else np.nan
        ),
        "average_precision": (
            float(average_precision_score(y, p))
            if both_classes else np.nan
        ),
        "false_positive_rate": (
            float(fp / (fp + tn))
            if fp + tn else np.nan
        ),
        "false_negative_rate": (
            float(fn / (fn + tp))
            if fn + tp else np.nan
        ),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(
            log_loss(y, clipped, labels=[0, 1])
        ),
        "ece": float(ece),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def paired_repository_f1_bootstrap(
    repositories,
    labels,
    candidate_scores,
    reference_scores,
    threshold=0.5,
    replicates=10000,
    seed=42
):

    repos = np.asarray(repositories, dtype=str)
    y = np.asarray(labels)

    candidate = np.asarray(
        candidate_scores, dtype=np.float64
    )

    reference = np.asarray(
        reference_scores, dtype=np.float64
    )

    assert repos.ndim == 1
    assert len(repos) == len(y)

    assert replicates > 0

    candidate_metrics = evaluate_binary(
        y, candidate, threshold
    )

    reference_metrics = evaluate_binary(
        y, reference, threshold
    )

    unique_repos, repo_index = np.unique(
        repos, return_inverse=True
    )

    assert len(unique_repos) >= 2

    rng = np.random.default_rng(seed)

    cluster_weights = rng.multinomial(
        len(unique_repos),
        np.full(
            len(unique_repos),
            1 / len(unique_repos)
        ),
        size=replicates
    )

    def weighted_f1(scores):

        pred = scores >= threshold

        tp = np.bincount(
            repo_index,
            weights=(y == 1) & pred,
            minlength=len(unique_repos)
        )

        fp = np.bincount(
            repo_index,
            weights=(y == 0) & pred,
            minlength=len(unique_repos)
        )

        fn = np.bincount(
            repo_index,
            weights=(y == 1) & ~pred,
            minlength=len(unique_repos)
        )

        tp = cluster_weights @ tp
        fp = cluster_weights @ fp
        fn = cluster_weights @ fn

        denominator = 2 * tp + fp + fn

        return np.divide(
            2 * tp,
            denominator,
            out=np.full(
                replicates, np.nan
            ),
            where=denominator > 0
        )

    differences = (
        weighted_f1(candidate)
        - weighted_f1(reference)
    )

    valid = differences[np.isfinite(differences)]

    assert len(valid) > 0

    lower, upper = np.quantile(
        valid, [0.025, 0.975]
    )

    return {
        "candidate_f1": candidate_metrics["f1"],
        "reference_f1": reference_metrics["f1"],
        "observed_difference": (
            candidate_metrics["f1"]
            - reference_metrics["f1"]
        ),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "repositories": int(len(unique_repos)),
        "replicates": int(replicates),
        "valid_replicates": int(len(valid)),
        "invalid_replicates": int(
            replicates - len(valid)
        ),
        "supports_positive_difference": bool(lower > 0)
    }, differences
