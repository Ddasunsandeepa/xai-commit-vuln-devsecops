
"""
E11-A2: Numerical stability investigation.

Preserves the original E11-A acceptance criteria.
Development validation only.
No training or held-out test access.
"""

import json
import time
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from train_codejit_codebert import build_tokens
from run_codejit_large_baselines import load_records


ROOT = Path(__file__).resolve().parents[1]

VAL = ROOT / "reports/codejit_train_val_v3/val_manifest.csv"

EXTRACTION = ROOT / "reports/codejit_extraction_v1"

RUN = ROOT / "reports/codejit_graphcodebert_v3/code/code"

CHECKPOINT = RUN / "best_model"

PREVIOUS = ROOT / "reports/codejit_e11a_baseline_replay"

OUT = ROOT / "reports/codejit_e11a2_numerical_stability"

OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["repo", "commit_id"]

TOLERANCE = 1e-4
THRESHOLD = 0.5


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def compare(reference, candidate):

    delta = np.abs(reference - candidate)

    return {
        "mean_absolute_difference": float(delta.mean()),
        "median_absolute_difference": float(np.median(delta)),
        "p95_absolute_difference": float(
            np.quantile(delta, 0.95)
        ),
        "p99_absolute_difference": float(
            np.quantile(delta, 0.99)
        ),
        "max_absolute_difference": float(delta.max()),
        "rows_above_original_tolerance": int(
            (delta > TOLERANCE).sum()
        ),
        "classification_disagreements": int(
            (
                (reference >= THRESHOLD)
                != (candidate >= THRESHOLD)
            ).sum()
        ),
        "within_original_tolerance": bool(
            delta.max() <= TOLERANCE
        )
    }


def main():

    print("=" * 70)
    print("E11-A2 — NUMERICAL STABILITY")
    print("=" * 70)

    previous = json.loads(
        (PREVIOUS / "summary.json").read_text()
    )

    provenance = previous["provenance"]

    checks = {
        "val_manifest_sha256": VAL,
        "frozen_predictions_sha256":
            RUN / "validation_predictions.csv",
        "checkpoint_config_sha256":
            CHECKPOINT / "config.json",
        "checkpoint_weights_sha256":
            CHECKPOINT / "model.safetensors"
    }

    for key, path in checks.items():

        assert sha256(path) == provenance[key], key

        print("[PASS]", key)

    implementation_files = {
        "original_token_builder":
            ROOT / "src/train_codejit_codebert.py",
        "original_patch_loader":
            ROOT / "src/run_codejit_large_baselines.py",
        "tokenizer_json":
            CHECKPOINT / "tokenizer.json",
        "tokenizer_config":
            CHECKPOINT / "tokenizer_config.json"
    }

    for key, path in implementation_files.items():

        assert (
            sha256(path)
            == previous["implementation_hashes"][key]
        ), f"Implementation changed: {key}"

    val = pd.read_csv(VAL)

    assert len(val) == 323
    assert val.repo.nunique() == 63
    assert set(val.subset.unique()) == {"validation"}
    assert not val.duplicated(KEYS).any()

    messages, patches, audit = load_records(
        val, EXTRACTION, 32768
    )

    historical = pd.read_csv(
        RUN / "validation_predictions.csv"
    )

    old_replay = pd.read_csv(
        PREVIOUS / "baseline_replay_predictions.csv"
    )

    assert len(historical) == len(old_replay) == len(val)

    frame = val[KEYS + ["label"]].merge(
        historical[
            KEYS + ["label", "probability_positive"]
        ].rename(columns={
            "label": "historical_label",
            "probability_positive": "historical_score"
        }),
        on=KEYS,
        validate="one_to_one"
    )

    frame = frame.merge(
        old_replay[
            KEYS + ["replay_probability"]
        ],
        on=KEYS,
        validate="one_to_one"
    )

    assert len(frame) == 323

    assert frame.label.eq(
        frame.historical_label
    ).all()

    assert frame[KEYS].equals(
        val[KEYS].reset_index(drop=True)
    )

    assert torch.cuda.is_available()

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

    sequences = []

    for message, patch in zip(messages, patches):

        ids, _, _ = build_tokens(
            tokenizer,
            message,
            patch,
            "code",
            256,
            64
        )

        sequences.append(ids)

    assert len(sequences) == 323
    assert max(map(len, sequences)) <= 256

    def predict(batch_size):

        probabilities = []

        torch.cuda.synchronize()

        start = time.perf_counter()

        with torch.inference_mode():

            for i in range(
                0, len(sequences), batch_size
            ):

                encoded = tokenizer.pad(
                    {
                        "input_ids":
                            sequences[i:i + batch_size]
                    },
                    padding=True,
                    return_tensors="pt"
                )

                encoded = {
                    k: v.to(device)
                    for k, v in encoded.items()
                }

                logits = model(**encoded).logits

                scores = torch.softmax(
                    logits.float(), dim=-1
                )[:, 1]

                probabilities.extend(
                    scores.cpu().tolist()
                )

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        probabilities = np.asarray(
            probabilities, dtype=np.float64
        )

        assert len(probabilities) == len(val)
        assert np.isfinite(probabilities).all()

        return probabilities, elapsed

    # Repeat identical settings, then vary batch size.
    configurations = [
        ("batch4_repeat1", 4),
        ("batch4_repeat2", 4),
        ("batch1", 1),
        ("batch8", 8),
        ("batch16", 16)
    ]

    results = []

    historical_scores = frame[
        "historical_score"
    ].to_numpy()

    previous_scores = frame[
        "replay_probability"
    ].to_numpy()

    current_reference = None

    for name, batch_size in configurations:

        print("\nRunning:", name)

        scores, elapsed = predict(batch_size)

        if current_reference is None:
            current_reference = scores.copy()

        frame[name] = scores

        result = {
            "configuration": name,
            "batch_size": batch_size,
            "runtime_seconds": elapsed,
            "vs_historical": compare(
                historical_scores, scores
            ),
            "vs_previous_replay": compare(
                previous_scores, scores
            ),
            "vs_current_batch4": compare(
                current_reference, scores
            )
        }

        results.append(result)

        print(json.dumps(result, indent=2))

    repeat_comparison = compare(
        frame["batch4_repeat1"].to_numpy(),
        frame["batch4_repeat2"].to_numpy()
    )

    stable_current_baseline = (
        repeat_comparison[
            "classification_disagreements"
        ] == 0
        and repeat_comparison[
            "within_original_tolerance"
        ]
        and results[0]["vs_previous_replay"][
            "classification_disagreements"
        ] == 0
        and results[0]["vs_previous_replay"][
            "within_original_tolerance"
        ]
        and results[0]["vs_historical"][
            "classification_disagreements"
        ] == 0
    )

    frame["historical_absolute_difference"] = (
        frame["historical_score"]
        - frame["batch4_repeat1"]
    ).abs()

    frame["historical_threshold_margin"] = (
        frame["historical_score"] - THRESHOLD
    ).abs()

    frame.to_csv(
        OUT / "stability_predictions.csv",
        index=False
    )

    frame.sort_values(
        "historical_absolute_difference",
        ascending=False
    ).head(20).to_csv(
        OUT / "largest_numerical_differences.csv",
        index=False
    )

    summary = {
        "experiment": "E11-A2",
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True
        ).strip(),
        "validation_rows": len(val),
        "validation_repositories": int(
            val.repo.nunique()
        ),
        "provenance": provenance,
        "original_tolerance": TOLERANCE,
        "original_e11a_pass":
            previous["replay_comparison"]["replay_pass"],
        "environment": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "attention_implementation": str(
                getattr(
                    model.config,
                    "_attn_implementation",
                    None
                )
            ),
            "float32_matmul_precision":
                torch.get_float32_matmul_precision(),
            "deterministic_algorithms":
                torch.are_deterministic_algorithms_enabled()
        },
        "configurations": results,
        "repeat_comparison": repeat_comparison,
        "stable_current_baseline": stable_current_baseline,
        "heldout_test_accessed": False
    }

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n" + "=" * 70)
    print("E11-A2 FINAL SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=2))

    print("\nReports saved:", OUT)

    if stable_current_baseline:
        print("\nPASS: Current baseline stability.")
    else:
        print("\nREVIEW REQUIRED: Current baseline instability.")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
