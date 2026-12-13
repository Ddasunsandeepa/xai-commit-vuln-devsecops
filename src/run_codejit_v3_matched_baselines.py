import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from run_codejit_large_baselines import (
    load_manifest,
    load_records
)


TRAIN_HASH = (
    "22fe1a4a193865c47ab1276752d82f4c4"
    "b7ca65c9128882a363df938be124981"
)

VAL_HASH = (
    "1e284c9c6647b615fce51a9bb33a9da711"
    "2edf0fca33bdbb72d866e818ab15c1"
)

PATCH_CAP = 32768
SEED = 42


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def make_pipeline():

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=15000,
                lowercase=True,
                token_pattern=r"(?u)\b\w\w+\b",
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                solver="liblinear",
                random_state=SEED
            )
        )
    ])


def evaluate(y, scores):

    predicted = (scores >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predicted, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y, predicted)
        ),
        "precision": float(
            precision_score(
                y, predicted, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y, predicted, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y, predicted, zero_division=0
            )
        ),
        "mcc": float(
            matthews_corrcoef(y, predicted)
        ),
        "roc_auc": float(
            roc_auc_score(y, scores)
        ),
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--extraction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, required=True)

    args = parser.parse_args()

    # Fail closed: only the exact frozen development
    # manifests are accepted by this runner.

    assert sha256(args.train) == TRAIN_HASH
    assert sha256(args.validation) == VAL_HASH

    train = load_manifest(args.train)
    val = load_manifest(args.validation)

    assert len(train) == 1263
    assert len(val) == 323

    assert train["repo"].nunique() == 326
    assert val["repo"].nunique() == 63

    assert set(train["repo"]).isdisjoint(
        set(val["repo"])
    )

    for frame in [train, val]:

        assert not frame.duplicated(
            ["repo", "commit_id"]
        ).any()

    # Inspect the historical loader return contract
    # before allowing any fitting.

    train_records = load_records(
        train, args.extraction, PATCH_CAP
    )

    val_records = load_records(
        val, args.extraction, PATCH_CAP
    )

    print("Training loader return type:", type(train_records))
    print("Validation loader return type:", type(val_records))

    # The adapter is intentionally validated before fitting.
    # It is supplied in the next notebook cell.

    from codejit_v3_baseline_adapter import adapt_records

    train_data = adapt_records(train_records, train)
    val_data = adapt_records(val_records, val)

    for data, manifest in [
        (train_data, train),
        (val_data, val)
    ]:

        assert len(data) == len(manifest)

        assert data[
            ["repo", "commit_id", "label"]
        ].reset_index(drop=True).equals(
            manifest[
                ["repo", "commit_id", "label"]
            ].reset_index(drop=True)
        )

    args.output.mkdir(parents=True, exist_ok=False)
    args.model_output.mkdir(parents=True, exist_ok=False)

    metrics = []
    predictions = []
    model_inventory = []

    def texts(frame, mode):

        if mode == "message":
            return frame["message"].tolist()

        if mode == "code":
            return frame["code"].tolist()

        return [
            f"MESSAGE {message}\nCODE {code}"
            for message, code in zip(
                frame["message"], frame["code"]
            )
        ]

    for mode in ["message", "code", "combined"]:

        started = time.perf_counter()

        model = make_pipeline()

        model.fit(
            texts(train_data, mode),
            train_data["label"].to_numpy()
        )

        assert model.classes_.tolist() == [0, 1]

        scores = model.predict_proba(
            texts(val_data, mode)
        )[:, 1]

        assert np.isfinite(scores).all()

        result = evaluate(
            val_data["label"].to_numpy(),
            scores
        )

        result.update({
            "model": f"tfidf_lr_{mode}",
            "commits": len(val_data),
            "repositories": val_data["repo"].nunique(),
            "seconds": time.perf_counter() - started
        })

        metrics.append(result)

        frame = val_data[
            ["repo", "commit_id", "label"]
        ].copy()

        frame["model"] = f"tfidf_lr_{mode}"
        frame["score"] = scores
        frame["prediction"] = (
            scores >= 0.5
        ).astype(int)

        predictions.append(frame)

        path = args.model_output / f"tfidf_lr_{mode}.joblib"

        joblib.dump(model, path)

        # Verify persisted model can reproduce its scores.

        restored = joblib.load(path)

        restored_scores = restored.predict_proba(
            texts(val_data, mode)
        )[:, 1]

        assert np.array_equal(scores, restored_scores)

        model_inventory.append({
            "file": path.name,
            "sha256": sha256(path),
            "bytes": path.stat().st_size
        })

        print(result)

    pd.DataFrame(metrics).to_csv(
        args.output / "metrics.csv",
        index=False
    )

    pd.concat(
        predictions, ignore_index=True
    ).to_csv(
        args.output / "validation_predictions.csv",
        index=False
    )

    report = {
        "train_manifest_sha256": TRAIN_HASH,
        "validation_manifest_sha256": VAL_HASH,
        "train_commits": 1263,
        "validation_commits": 323,
        "repository_overlap": 0,
        "patch_byte_cap": PATCH_CAP,
        "threshold": 0.5,
        "seed": SEED,
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "models": model_inventory,
        "heldout_test_accessed": False
    }

    with (args.output / "summary.json").open("x") as f:
        json.dump(report, f, indent=2)

    print("\nMATCHED V3 BASELINES COMPLETED")


if __name__ == "__main__":
    main()
