
"""E11-B1: Budget-aware overlapping-window inference.

Development validation only.
Frozen GraphCodeBERT code-only checkpoint.
No training, threshold tuning or held-out evaluation.
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import hashlib
import json
import time
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers

from transformers import (
    RobertaTokenizerFast,
    RobertaForSequenceClassification,
)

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

from train_codejit_codebert import build_tokens
from run_codejit_large_baselines import load_records


ROOT = Path(__file__).resolve().parents[1]

RUN = ROOT / "reports/codejit_graphcodebert_v3/code/code"
MODEL = RUN / "best_model"

VAL_PATH = ROOT / "reports/codejit_train_val_v3/val_manifest.csv"
EXTRACTION = ROOT / "reports/codejit_extraction_v1"

A2 = ROOT / "reports/codejit_e11a2_numerical_stability"

OUT = ROOT / "reports/codejit_e11b1_multiwindow"

MAX_PATCH_BYTES = 32768
MAX_LENGTH = 256
CONTENT_LENGTH = 254
OVERLAP = 32
STRIDE = CONTENT_LENGTH - OVERLAP

BUDGETS = (1, 2, 4, 8, 16)
METHODS = ("max", "mean", "top3_mean")

BATCH_SIZE = 4
THRESHOLD = 0.50
TOLERANCE = 0.0001

DEVICE = "cuda:0"

KEYS = ["repo", "commit_id"]


EXPECTED_HASHES = {
    VAL_PATH:
        "1e284c9c6647b615fce51a9bb33a9da7112edf0fca33bdbb72d866e818ab15c1",

    RUN / "validation_predictions.csv":
        "4cc0905bca894fa9f97f709d83eed9d387b8e91d02fc5947a64c0c2894430bc5",

    MODEL / "config.json":
        "a4739183b428522b544fc891a84943308dd34b1bdf4ced8b08e823bf834076c7",

    MODEL / "model.safetensors":
        "e045bb03c82c60ebf85e9c29864e10c189d44ae26c0a9bcf05eeb7667b0dc6f7",

    MODEL / "tokenizer.json":
        "2bb1a22cfbe25b8e5a232b7fc4d7fc5073923b45724a5f813b00811bb6620f66",

    MODEL / "tokenizer_config.json":
        "aa6a8a3f069d2d98c09444ee3f9671d64c29ce647473dccd78169b10c490d359",

    ROOT / "src/train_codejit_codebert.py":
        "ed48b8c4341f5c7dd43fdfe489995a6842e7a34f5cdadde0bd6e3a5b7c1d6b8e",

    ROOT / "src/run_codejit_large_baselines.py":
        "d19c5a05b0927298c08d82c05ea7259bcd29a30996c8b4970bc0af72d7b4a3f7",

    A2 / "summary.json":
        "2837bd227c7dc706e1fb529d511dca6374b04a5559483f287ba58150467f184b",

    A2 / "stability_predictions.csv":
        "42b0641a7b95ca62e051375f94d9eae64f7f789be541df280a2d62773b32cfff",
}


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False),
        encoding="utf-8"
    )


def verify_artifacts():
    fingerprints = {}

    for path, expected in EXPECTED_HASHES.items():
        assert path.is_file(), f"Missing: {path}"

        actual = sha256_file(path)

        assert actual == expected, f"Hash mismatch: {path}"

        relative = str(path.relative_to(ROOT))

        fingerprints[relative] = actual

        print("PASS |", relative, flush=True)

    return fingerprints


def build_windows(tokens, budget=16):
    assert budget in BUDGETS

    if not tokens:
        return [{
            "window_index": 0,
            "start": 0,
            "end": 0,
            "input_ids": [0, 2]
        }]

    windows = []

    for index in range(budget):
        start = index * STRIDE

        if start >= len(tokens):
            break

        end = min(start + CONTENT_LENGTH, len(tokens))

        ids = [0] + tokens[start:end] + [2]

        assert len(ids) <= MAX_LENGTH

        windows.append({
            "window_index": index,
            "start": start,
            "end": end,
            "input_ids": ids
        })

        if end == len(tokens):
            break

    return windows


def aggregate_scores(scores, method):
    scores = np.asarray(scores, dtype=np.float64)

    assert scores.ndim == 1
    assert len(scores) > 0
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()

    if method == "max":
        return float(scores.max())

    if method == "mean":
        return float(scores.mean())

    if method == "top3_mean":
        return float(np.sort(scores)[-min(3, len(scores)):].mean())

    raise ValueError(method)


def infer_sequences(model, tokenizer, sequences):
    scores = []

    torch.cuda.synchronize()

    started = time.perf_counter()

    with torch.inference_mode():
        for start in range(0, len(sequences), BATCH_SIZE):

            batch = sequences[start:start + BATCH_SIZE]

            encoded = tokenizer.pad(
                {"input_ids": batch},
                padding=True,
                return_attention_mask=True,
                return_tensors="pt"
            )

            encoded = {
                key: value.to(DEVICE)
                for key, value in encoded.items()
            }

            logits = model(**encoded).logits

            assert logits.shape == (len(batch), 2)
            assert torch.isfinite(logits).all()

            probabilities = torch.softmax(
                logits.float(),
                dim=-1
            )[:, 1]

            scores.extend(
                probabilities.cpu().tolist()
            )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - started

    scores = np.asarray(scores, dtype=np.float64)

    assert len(scores) == len(sequences)
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()

    return scores, elapsed


def classification_metrics(labels, scores):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=np.float64)

    predictions = (scores >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(
            labels, predictions, zero_division=0
        )),
        "recall": float(recall_score(
            labels, predictions, zero_division=0
        )),
        "f1": float(f1_score(
            labels, predictions, zero_division=0
        )),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(
            average_precision_score(labels, scores)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def transitions(labels, baseline, candidate):
    y = np.asarray(labels, dtype=int)

    base = (np.asarray(baseline) >= THRESHOLD).astype(int)
    cand = (np.asarray(candidate) >= THRESHOLD).astype(int)

    return {
        "fn_recovered": int(
            ((y == 1) & (base == 0) & (cand == 1)).sum()
        ),
        "tp_lost": int(
            ((y == 1) & (base == 1) & (cand == 0)).sum()
        ),
        "fp_introduced": int(
            ((y == 0) & (base == 0) & (cand == 1)).sum()
        ),
        "fp_corrected": int(
            ((y == 0) & (base == 1) & (cand == 0)).sum()
        ),
        "prediction_changes": int((base != cand).sum()),
    }


def main():
    print("=" * 70)
    print("E11-B1: MULTI-WINDOW INFERENCE")
    print("=" * 70)

    assert not OUT.exists(), (
        "Output directory already exists. "
        "Preserve existing evidence before another run."
    )

    fingerprints = verify_artifacts()

    a2_summary = json.loads(
        (A2 / "summary.json").read_text(encoding="utf-8")
    )

    assert a2_summary["stable_current_baseline"] is True
    assert a2_summary["original_e11a_pass"] is False
    assert a2_summary["heldout_test_accessed"] is False

    # Only the frozen development validation allocation is loaded.
    val = pd.read_csv(VAL_PATH)

    assert len(val) == 323
    assert val["repo"].nunique() == 63
    assert set(val["subset"]) == {"validation"}
    assert set(val["label"]) == {0, 1}
    assert set(val["status"]) == {"ok"}
    assert not val.duplicated(KEYS).any()

    assert val["patch_valid"].astype(str).str.lower().isin(
        ["true", "1"]
    ).all()

    a2 = pd.read_csv(A2 / "stability_predictions.csv")

    assert len(a2) == 323
    assert not a2.duplicated(KEYS).any()

    aligned = val[KEYS + ["label"]].merge(
        a2[KEYS + ["label", "batch4_repeat1"]],
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("", "_a2"),
        sort=False
    )

    assert aligned["batch4_repeat1"].notna().all()
    assert aligned["label"].equals(aligned["label_a2"])

    assert aligned[KEYS].equals(val[KEYS])

    labels = val["label"].to_numpy(dtype=int)

    reference = aligned["batch4_repeat1"].to_numpy(
        dtype=np.float64
    )

    print("\n=== VALIDATION ALLOCATION ===")
    print("Commits:", len(val))
    print("Repositories:", val["repo"].nunique())

    # Reuse the original historical loader.
    messages, patches, audit = load_records(
        val,
        EXTRACTION,
        MAX_PATCH_BYTES
    )

    assert len(patches) == len(val)
    assert audit[KEYS].equals(val[KEYS])
    assert audit["label"].equals(val["label"])

    assert torch.cuda.is_available()

    torch.set_float32_matmul_precision("highest")

    environment = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "float32_matmul_precision":
            torch.get_float32_matmul_precision(),
        "deterministic_algorithms":
            torch.are_deterministic_algorithms_enabled(),
    }

    for key, value in environment.items():
        assert value == a2_summary["environment"][key], (
            f"Environment mismatch: {key}"
        )

    print("\n=== LOADING FROZEN MODEL ===")

    tokenizer = RobertaTokenizerFast.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False
    )

    assert tokenizer.bos_token_id == 0
    assert tokenizer.eos_token_id == 2
    assert tokenizer.pad_token_id == 1
    assert tokenizer.padding_side == "right"

    model, loading_info = (
        RobertaForSequenceClassification.from_pretrained(
            MODEL,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            ignore_mismatched_sizes=False,
            output_loading_info=True,
            attn_implementation="sdpa"
        )
    )

    for key in (
        "missing_keys",
        "unexpected_keys",
        "mismatched_keys",
        "error_msgs"
    ):
        assert not loading_info.get(key), (
            f"Model loading problem: {key}"
        )

    model = model.float().to(DEVICE).eval()

    assert model.config.num_labels == 2
    assert sum(p.numel() for p in model.parameters()) == 124647170

    environment["attention_implementation"] = (
        model.config._attn_implementation
    )

    assert environment["attention_implementation"] == (
        a2_summary["environment"]["attention_implementation"]
    )

    print(json.dumps(environment, indent=2))

    # Construct all windows before inference.
    prepared = []
    prefix_sequences = []
    additional_sequences = []
    additional_refs = []

    preparation_start = time.perf_counter()

    for i, patch in enumerate(patches):

        tokens = tokenizer.encode(
            patch,
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )

        historical_ids, _, historical_truncated = build_tokens(
            tokenizer,
            messages[i],
            patch,
            "code",
            MAX_LENGTH,
            0
        )

        windows = build_windows(tokens, max(BUDGETS))

        assert windows[0]["input_ids"] == historical_ids
        assert historical_truncated == (
            len(tokens) > CONTENT_LENGTH
        )

        assert windows[-1]["end"] == min(
            len(tokens),
            CONTENT_LENGTH + (len(windows) - 1) * STRIDE
        )

        prepared.append({
            "prefix_token_count": len(tokens),
            "windows": windows
        })

        prefix_sequences.append(
            windows[0]["input_ids"]
        )

        for window in windows[1:]:
            additional_sequences.append(
                window["input_ids"]
            )

            additional_refs.append(
                (i, window["window_index"])
            )

    preparation_seconds = (
        time.perf_counter() - preparation_start
    )

    print("\n=== PREPROCESSING ===")
    print("Exact prefix ID parity:", len(prefix_sequences))
    print("Additional windows:", len(additional_sequences))

    # Independently score the original prefix allocation first.
    # Preserve manifest order and batch size four.
    torch.cuda.reset_peak_memory_stats()

    baseline, baseline_seconds = infer_sequences(
        model,
        tokenizer,
        prefix_sequences
    )

    baseline_peak_mib = (
        torch.cuda.max_memory_allocated() / 1024**2
    )

    differences = np.abs(baseline - reference)

    disagreements = int(
        (
            (baseline >= THRESHOLD)
            != (reference >= THRESHOLD)
        ).sum()
    )

    baseline_check = {
        "max_absolute_difference": float(differences.max()),
        "mean_absolute_difference": float(differences.mean()),
        "classification_disagreements": disagreements,
        "tolerance": TOLERANCE,
        "passed": bool(
            differences.max() <= TOLERANCE
            and disagreements == 0
        ),
    }

    print("\n=== E11-A2 BASELINE GATE ===")
    print(json.dumps(baseline_check, indent=2))

    assert baseline_check["passed"], (
        "Baseline verification failed. "
        "Do not interpret multi-window results."
    )

    # Additional windows are scored once.
    torch.cuda.reset_peak_memory_stats()

    extra_scores, extra_seconds = infer_sequences(
        model,
        tokenizer,
        additional_sequences
    )

    extra_peak_mib = (
        torch.cuda.max_memory_allocated() / 1024**2
    )

    score_map = {
        (i, 0): float(score)
        for i, score in enumerate(baseline)
    }

    score_map.update({
        key: float(score)
        for key, score in zip(additional_refs, extra_scores)
    })

    print("\n=== INFERENCE COMPLETE ===")
    print("Prefix windows:", len(baseline))
    print("Additional windows:", len(extra_scores))
    print("Total windows:", len(score_map))

    window_rows = []
    commit_rows = []
    coverage_rows = []

    for i, row in enumerate(val.itertuples(index=False)):

        item = prepared[i]
        windows = item["windows"]
        token_count = item["prefix_token_count"]

        identity = {
            "repo": row.repo,
            "commit_id": row.commit_id,
            "label": int(row.label)
        }

        for window in windows:

            index = window["window_index"]

            window_rows.append({
                **identity,
                "window_index": index,
                "token_start": window["start"],
                "token_end_exclusive": window["end"],
                "content_tokens":
                    window["end"] - window["start"],
                "model_input_tokens":
                    len(window["input_ids"]),
                "prefix_token_count": token_count,
                "window_score": score_map[(i, index)]
            })

        for budget in BUDGETS:

            selected = windows[:budget]

            scores = [
                score_map[(i, w["window_index"])]
                for w in selected
            ]

            # Windows are contiguous with overlap.
            # Their final end is the unique covered prefix length.
            covered = selected[-1]["end"]

            assert covered == min(
                token_count,
                CONTENT_LENGTH + (budget - 1) * STRIDE
            )

            ratio = (
                covered / token_count
                if token_count > 0
                else None
            )

            coverage = {
                **identity,
                "budget": budget,
                "actual_windows": len(selected),
                "patch_bytes": int(row.patch_bytes),
                "selected_patch_bytes": min(
                    int(row.patch_bytes), MAX_PATCH_BYTES
                ),
                "byte_truncated":
                    bool(row.patch_bytes > MAX_PATCH_BYTES),
                "prefix_token_count": token_count,
                "covered_unique_tokens": covered,
                "uncovered_prefix_tokens":
                    token_count - covered,
                "prefix_token_coverage": ratio,
                "prefix_fully_covered":
                    bool(covered == token_count),
                "total_content_tokens_processed": sum(
                    w["end"] - w["start"]
                    for w in selected
                ),
            }

            coverage_rows.append(coverage)

            for method in METHODS:

                score = aggregate_scores(scores, method)

                if budget == 1:
                    assert abs(score - baseline[i]) <= 1e-12

                commit_rows.append({
                    **coverage,
                    "aggregation": method,
                    "baseline_score": float(baseline[i]),
                    "baseline_prediction":
                        int(baseline[i] >= THRESHOLD),
                    "score": score,
                    "prediction": int(score >= THRESHOLD),
                    "score_difference":
                        score - float(baseline[i]),
                    "max_score_window":
                        int(np.argmax(scores))
                })

    windows_df = pd.DataFrame(window_rows)
    commits_df = pd.DataFrame(commit_rows)
    coverage_df = pd.DataFrame(coverage_rows)

    assert len(commits_df) == 323 * 5 * 3
    assert len(coverage_df) == 323 * 5

    assert not commits_df.duplicated(
        KEYS + ["budget", "aggregation"]
    ).any()

    baseline_metrics = classification_metrics(
        labels,
        baseline
    )

    metric_rows = []
    transition_rows = []
    coverage_summary = []

    for budget in BUDGETS:

        c = coverage_df[
            coverage_df["budget"] == budget
        ]

        total_prefix_tokens = int(
            c["prefix_token_count"].sum()
        )

        total_covered_tokens = int(
            c["covered_unique_tokens"].sum()
        )

        coverage_summary.append({
            "budget": budget,
            "commits": len(c),
            "total_windows":
                int(c["actual_windows"].sum()),
            "mean_windows":
                float(c["actual_windows"].mean()),
            "mean_prefix_token_coverage":
                float(c["prefix_token_coverage"].mean()),
            "pooled_prefix_token_coverage":
                total_covered_tokens / total_prefix_tokens,
            "fully_covered_prefixes":
                int(c["prefix_fully_covered"].sum()),
            "remaining_token_truncated_commits":
                int((~c["prefix_fully_covered"]).sum()),
            "byte_truncated_commits":
                int(c["byte_truncated"].sum()),
            "total_unique_tokens":
                total_covered_tokens,
            "total_processed_content_tokens":
                int(c["total_content_tokens_processed"].sum())
        })

        for method in METHODS:

            subset = commits_df[
                (commits_df["budget"] == budget)
                & (commits_df["aggregation"] == method)
            ]

            assert len(subset) == 323

            assert subset[KEYS].reset_index(drop=True).equals(
                val[KEYS].reset_index(drop=True)
            )

            scores = subset["score"].to_numpy()

            metrics = classification_metrics(
                labels,
                scores
            )

            changes = transitions(
                labels,
                baseline,
                scores
            )

            metric_rows.append({
                "budget": budget,
                "aggregation": method,
                **metrics,
                "delta_f1":
                    metrics["f1"] - baseline_metrics["f1"],
                "delta_mcc":
                    metrics["mcc"] - baseline_metrics["mcc"],
                "delta_roc_auc":
                    metrics["roc_auc"] - baseline_metrics["roc_auc"],
                **changes
            })

            transition_rows.append({
                "budget": budget,
                "aggregation": method,
                **changes
            })

    metrics_df = pd.DataFrame(metric_rows)
    transitions_df = pd.DataFrame(transition_rows)
    coverage_summary_df = pd.DataFrame(coverage_summary)

    config = {
        "experiment": "E11-B1",
        "model": "frozen GraphCodeBERT code-only",
        "validation_rows": 323,
        "validation_repositories": 63,
        "max_patch_bytes": MAX_PATCH_BYTES,
        "max_length": MAX_LENGTH,
        "content_length": CONTENT_LENGTH,
        "overlap": OVERLAP,
        "stride": STRIDE,
        "budgets": list(BUDGETS),
        "aggregation_methods": list(METHODS),
        "batch_size": BATCH_SIZE,
        "precision": "FP32",
        "threshold": THRESHOLD,
        "baseline_tolerance": TOLERANCE,
        "training_performed": False,
        "heldout_test_accessed": False,
        "coverage_denominator":
            "all tokens within the selected 32768-byte prefix",
        "changed_line_coverage_measured": False,
        "window_scores_are_calibrated": False,
        "environment": environment,
        "provenance": fingerprints,
        "script_sha256": sha256_file(Path(__file__)),
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True
        ).strip()
    }

    summary = {
        **config,
        "original_e11a_numerical_pass": False,
        "baseline_check": baseline_check,
        "baseline_metrics": baseline_metrics,
        "runtime": {
            "window_preparation_seconds":
                preparation_seconds,
            "prefix_inference_seconds":
                baseline_seconds,
            "additional_inference_seconds":
                extra_seconds,
            "total_inference_seconds":
                baseline_seconds + extra_seconds,
            "prefix_windows":
                len(baseline),
            "additional_windows":
                len(extra_scores),
            "total_windows":
                len(score_map),
            "prefix_peak_allocated_gpu_mib":
                baseline_peak_mib,
            "additional_peak_allocated_gpu_mib":
                extra_peak_mib,
            "per_budget_latency_measured": False
        },
        "coverage_by_budget": coverage_summary,
        "metrics": metric_rows,
        "limitations": [
            "Development validation only.",
            "Original 32 KiB byte cap retained.",
            "Coverage measures prefix tokens, not full patches.",
            "Changed-line coverage is not measured in E11-B1.",
            "Window scores are not vulnerability localization labels.",
            "Aggregated scores are not calibrated probabilities.",
            "Additional windows are scored once and reused.",
            "Per-budget inference latency is not directly measured.",
            "No statistical significance claim is made."
        ]
    }

    OUT.mkdir(parents=True, exist_ok=False)

    write_json(OUT / "experiment_config.json", config)
    write_json(OUT / "summary.json", summary)

    windows_df.to_csv(
        OUT / "window_predictions.csv", index=False
    )

    commits_df.to_csv(
        OUT / "commit_predictions.csv", index=False
    )

    metrics_df.to_csv(
        OUT / "budget_metrics.csv", index=False
    )

    coverage_df.to_csv(
        OUT / "coverage_metrics.csv", index=False
    )

    coverage_summary_df.to_csv(
        OUT / "coverage_summary.csv", index=False
    )

    transitions_df.to_csv(
        OUT / "classification_transitions.csv", index=False
    )

    print("\n=== BASELINE METRICS ===")
    print(json.dumps(baseline_metrics, indent=2))

    print("\n=== ALL BUDGET RESULTS ===")

    columns = [
        "budget",
        "aggregation",
        "precision",
        "recall",
        "f1",
        "mcc",
        "roc_auc",
        "average_precision",
        "delta_f1",
        "fn_recovered",
        "tp_lost",
        "fp_introduced",
        "fp_corrected"
    ]

    print(
        metrics_df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n=== COVERAGE RESULTS ===")

    print(
        coverage_summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n=== RUNTIME ===")
    print(json.dumps(summary["runtime"], indent=2))

    print("\n=== REPORT ARTIFACTS ===")

    for path in sorted(OUT.iterdir()):
        print(
            path.name,
            f"{path.stat().st_size / 1024:.2f} KiB"
        )

    print("\nE11-B1 COMPLETED SUCCESSFULLY")
    print("No training performed.")
    print("No held-out test allocation accessed.")


if __name__ == "__main__":
    main()
