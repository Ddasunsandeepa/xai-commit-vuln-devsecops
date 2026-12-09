
"""
E11-A: Historical GraphCodeBERT baseline replay.

Development validation only.
No training.
No held-out test access.
"""

import hashlib
import inspect
import json
import subprocess
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import transformers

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

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from train_codejit_codebert import build_tokens

from run_codejit_large_baselines import (
    load_records,
)


ROOT = Path(__file__).resolve().parents[1]

VAL_PATH = ROOT / (
    "reports/codejit_train_val_v3/val_manifest.csv"
)

EXTRACTION = ROOT / (
    "reports/codejit_extraction_v1"
)

RUN = ROOT / (
    "reports/codejit_graphcodebert_v3/code/code"
)

CHECKPOINT = RUN / "best_model"

HISTORICAL = RUN / "validation_predictions.csv"

E10_SUMMARY = ROOT / (
    "reports/codejit_explainability_v1/"
    "code_pilot/summary.json"
)

OUT = ROOT / (
    "reports/codejit_e11a_baseline_replay"
)

MAX_LENGTH = 256
MESSAGE_BUDGET = 64
MAX_PATCH_BYTES = 32768
BATCH_SIZE = 4
THRESHOLD = 0.5

EXPECTED_ROWS = 323
EXPECTED_REPOS = 63

# Proposed replay tolerance, not a historical value.
PROBABILITY_TOLERANCE = 1e-4

KEYS = ["repo", "commit_id"]


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def metrics(y_true, probabilities):

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true, predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true, predictions,
                zero_division=0
            )
        ),
        "mcc": float(
            matthews_corrcoef(y_true, predictions)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "pr_auc_average_precision": float(
            average_precision_score(
                y_true, probabilities
            )
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("E11-A — HISTORICAL BASELINE REPLAY")
    print("=" * 70)

    # -------------------------------------------------
    # 1. Historical provenance
    # -------------------------------------------------

    summary = json.loads(
        E10_SUMMARY.read_text(encoding="utf-8")
    )

    checks = {
        "val_manifest_sha256": VAL_PATH,

        "frozen_predictions_sha256": HISTORICAL,

        "checkpoint_config_sha256":
            CHECKPOINT / "config.json",

        "checkpoint_weights_sha256":
            CHECKPOINT / "model.safetensors",
    }

    provenance = {}

    for key, path in checks.items():

        actual = sha256_file(path)

        assert actual == summary[key], (
            f"Provenance mismatch: {key}"
        )

        provenance[key] = actual

        print("[PASS]", key)

    # -------------------------------------------------
    # 2. Development validation cohort only
    # -------------------------------------------------

    val = pd.read_csv(VAL_PATH)

    assert len(val) == EXPECTED_ROWS

    assert val["repo"].nunique() == EXPECTED_REPOS

    assert set(val["subset"].unique()) == {
        "validation"
    }

    assert set(val["label"].unique()) == {0, 1}

    assert not val.duplicated(KEYS).any()

    assert val["patch_valid"].astype(
        str
    ).str.lower().eq("true").all()

    print("\nValidation commits:", len(val))
    print("Repositories:", val["repo"].nunique())

    # -------------------------------------------------
    # 3. Reuse historical patch loader
    # -------------------------------------------------

    print("\nLoading verified validation patches...")

    messages, patches, patch_audit = load_records(
        val,
        EXTRACTION,
        MAX_PATCH_BYTES
    )

    assert len(messages) == len(val)
    assert len(patches) == len(val)

    # -------------------------------------------------
    # 4. Load frozen model and tokenizer
    # -------------------------------------------------

    assert torch.cuda.is_available(), (
        "Enable Kaggle GPU acceleration."
    )

    device = torch.device("cuda:0")

    tokenizer = AutoTokenizer.from_pretrained(
        str(CHECKPOINT),
        local_files_only=True
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            str(CHECKPOINT),
            local_files_only=True,
            use_safetensors=True
        )
        .to(device)
        .float()
    )

    model.eval()

    assert model.config.num_labels == 2

    print("\nGPU:", torch.cuda.get_device_name(0))

    print("Model:", model.config.model_type)

    print(
        "Special tokens:",
        tokenizer.bos_token_id,
        tokenizer.eos_token_id
    )

    # -------------------------------------------------
    # 5. Reuse original token construction
    # -------------------------------------------------

    sequences = []
    token_audit = []

    for i, (message, patch) in enumerate(
        zip(messages, patches)
    ):

        ids, message_truncated, code_truncated = (
            build_tokens(
                tokenizer,
                message,
                patch,
                "code",
                MAX_LENGTH,
                MESSAGE_BUDGET
            )
        )

        assert len(ids) <= MAX_LENGTH

        sequences.append(ids)

        token_audit.append({
            "repo": val.iloc[i]["repo"],
            "commit_id": val.iloc[i]["commit_id"],
            "sequence_length": len(ids),
            "message_truncated": bool(
                message_truncated
            ),
            "code_truncated": bool(
                code_truncated
            )
        })

    print("\nEncoded sequences:", len(sequences))

    print(
        "Maximum sequence length:",
        max(map(len, sequences))
    )

    # -------------------------------------------------
    # 6. Historical inference replay
    # -------------------------------------------------

    probabilities = []

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()

    with torch.inference_mode():

        for offset in range(
            0, len(sequences), BATCH_SIZE
        ):

            batch = sequences[
                offset:offset + BATCH_SIZE
            ]

            encoded = tokenizer.pad(
                {"input_ids": batch},
                padding=True,
                return_tensors="pt"
            )

            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
            }

            logits = model(**encoded).logits

            scores = torch.softmax(
                logits.float(),
                dim=-1
            )[:, 1]

            probabilities.extend(
                scores.cpu().tolist()
            )

            processed = len(probabilities)

            if (
                processed % 40 == 0
                or processed == len(sequences)
            ):

                print(
                    f"Processed: "
                    f"{processed}/{len(sequences)}"
                )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    assert len(probabilities) == len(val)
    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    # -------------------------------------------------
    # 7. Match historical predictions by commit identity
    # -------------------------------------------------

    historical = pd.read_csv(HISTORICAL)

    required = {
        "repo",
        "commit_id",
        "label",
        "predicted",
        "probability_positive"
    }

    assert required.issubset(
        historical.columns
    )

    assert len(historical) == EXPECTED_ROWS

    assert not historical.duplicated(KEYS).any()

    replay = val[
        KEYS + ["label"]
    ].copy()

    replay["replay_probability"] = probabilities

    replay["replay_prediction"] = (
        probabilities >= THRESHOLD
    ).astype(int)

    historical = historical[
        KEYS + [
            "label",
            "predicted",
            "probability_positive"
        ]
    ].rename(columns={
        "label": "historical_label",
        "predicted": "historical_prediction",
        "probability_positive":
            "historical_probability"
    })

    comparison = replay.merge(
        historical,
        on=KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    assert comparison["_merge"].eq("both").all()

    assert len(comparison) == EXPECTED_ROWS

    assert comparison["label"].eq(
        comparison["historical_label"]
    ).all()

    historical_probs = comparison[
        "historical_probability"
    ].to_numpy(dtype=float)

    assert np.isfinite(historical_probs).all()

    assert (
        (historical_probs >= 0)
        & (historical_probs <= 1)
    ).all()

    assert np.array_equal(
        (historical_probs >= THRESHOLD).astype(int),
        comparison["historical_prediction"].to_numpy()
    ), "Historical threshold convention differs."

    comparison["absolute_difference"] = (
        comparison["replay_probability"]
        - comparison["historical_probability"]
    ).abs()

    comparison["prediction_match"] = (
        comparison["replay_prediction"]
        == comparison["historical_prediction"]
    )

    y_true = comparison["label"].to_numpy()

    historical_metrics = metrics(
        y_true,
        historical_probs
    )

    replay_metrics = metrics(
        y_true,
        comparison[
            "replay_probability"
        ].to_numpy(dtype=float)
    )

    # -------------------------------------------------
    # 8. Replay agreement
    # -------------------------------------------------

    agreement = float(
        comparison["prediction_match"].mean()
    )

    max_difference = float(
        comparison["absolute_difference"].max()
    )

    mean_difference = float(
        comparison["absolute_difference"].mean()
    )

    disagreements = int(
        (~comparison["prediction_match"]).sum()
    )

    replay_pass = (
        disagreements == 0
        and max_difference <= PROBABILITY_TOLERANCE
    )

    # -------------------------------------------------
    # 9. Save structured research evidence
    # -------------------------------------------------

    comparison.drop(
        columns=["_merge"]
    ).to_csv(
        OUT / "baseline_replay_predictions.csv",
        index=False
    )

    comparison.loc[
        ~comparison["prediction_match"]
    ].drop(
        columns=["_merge"]
    ).to_csv(
        OUT / "prediction_disagreements.csv",
        index=False
    )

    pd.DataFrame(token_audit).to_csv(
        OUT / "token_audit.csv",
        index=False
    )

    patch_audit.to_csv(
        OUT / "patch_audit.csv",
        index=False
    )

    result = {
        "experiment": "E11-A",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True
        ).strip(),

        "cohort": "development_validation",

        "validation_rows": len(val),

        "validation_repositories":
            int(val["repo"].nunique()),

        "configuration": {
            "model": "GraphCodeBERT-v3-code",
            "max_length": MAX_LENGTH,
            "message_budget": MESSAGE_BUDGET,
            "max_patch_bytes": MAX_PATCH_BYTES,
            "batch_size": BATCH_SIZE,
            "threshold": THRESHOLD,
            "precision": "float32",
            "training": False,
            "probability_tolerance":
                PROBABILITY_TOLERANCE,
        },

        "environment": {
            "torch": torch.__version__,
            "transformers":
                transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
        },

        "provenance": provenance,

        "implementation_hashes": {
            "experiment_script":
                sha256_file(Path(__file__)),

            "original_token_builder":
                sha256_file(
                    Path(inspect.getfile(build_tokens))
                ),

            "original_patch_loader":
                sha256_file(
                    Path(inspect.getfile(load_records))
                ),

            "tokenizer_json":
                sha256_file(
                    CHECKPOINT / "tokenizer.json"
                ),

            "tokenizer_config":
                sha256_file(
                    CHECKPOINT / "tokenizer_config.json"
                )
        },

        "historical_metrics": historical_metrics,

        "replay_metrics": replay_metrics,

        "replay_comparison": {
            "prediction_agreement": agreement,
            "prediction_disagreements": disagreements,
            "mean_absolute_difference":
                mean_difference,
            "max_absolute_difference":
                max_difference,
            "replay_pass": replay_pass,
        },

        "runtime": {
            "inference_seconds": elapsed,

            "mean_ms_per_commit":
                elapsed * 1000 / len(val),

            "peak_gpu_allocated_mb":
                torch.cuda.max_memory_allocated(
                    device
                ) / 1024**2,
        },

        "heldout_test_accessed": False
    }

    (OUT / "summary.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("E11-A RESULTS")
    print("=" * 70)

    print("\nHistorical metrics:")

    print(json.dumps(
        historical_metrics,
        indent=2
    ))

    print("\nReplay metrics:")

    print(json.dumps(
        replay_metrics,
        indent=2
    ))

    print("\nReplay comparison:")

    print(json.dumps(
        result["replay_comparison"],
        indent=2
    ))

    print("\nRuntime:")

    print(json.dumps(
        result["runtime"],
        indent=2
    ))

    print("\nReports saved:", OUT)

    if replay_pass:

        print("\nPASS: Historical baseline replay.")

    else:

        print(
            "\nREVIEW REQUIRED: "
            "Investigate replay differences "
            "before E11-B."
        )

        raise SystemExit(2)


if __name__ == "__main__":

    main()
