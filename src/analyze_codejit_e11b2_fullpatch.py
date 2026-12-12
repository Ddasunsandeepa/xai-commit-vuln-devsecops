
from pathlib import Path
import os
import json
import hashlib
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
import transformers

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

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

from analyze_codejit_e11b2_reachability import (
    ROOT,
    VAL,
    MODEL,
    EXTRACTION,
    CAP,
    BUDGETS,
    windows,
    verify_inputs,
    load_records
)

B1 = ROOT / "reports/codejit_e11b1_multiwindow"

A2 = ROOT / "reports/codejit_e11a2_numerical_stability"

REACH = ROOT / "reports/codejit_e11b2_reachability"

OUT = ROOT / "reports/codejit_e11b2_fullpatch"

BATCH_SIZE = 4
THRESHOLD = 0.50
TOLERANCE = 0.0001

METHODS = ["max", "mean", "top3_mean"]
MODES = ["capped", "full"]

EXPECTED = {
    MODEL / "model.safetensors":
        "e045bb03c82c60ebf85e9c29864e10c189d44ae26c0a9bcf05eeb7667b0dc6f7",

    MODEL / "config.json":
        "a4739183b428522b544fc891a84943308dd34b1bdf4ced8b08e823bf834076c7",

    ROOT / "src/train_codejit_codebert.py":
        "ed48b8c4341f5c7dd43fdfe489995a6842e7a34f5cdadde0bd6e3a5b7c1d6b8e",

    ROOT / "src/analyze_codejit_e11b1_multiwindow.py":
        "8bc320c854b0b3609672d1837e0b89d1197253d8c1139959d78b86b5556e903e",

    B1 / "budget_metrics.csv":
        "0dd0620efb7ce7b215daade398593345c287ff98ea26fcb4f7bd5a8f72f46e11",

    B1 / "commit_predictions.csv":
        "bd63909704a4a9fafa14ded55ecada507ff41fc41405657064b75176b73a470b",

    B1 / "coverage_summary.csv":
        "3cb935d765554bcf1be0aadd494e5b3ca0aa121f2b7ac9ec645682f42800a830",

    B1 / "experiment_config.json":
        "1940d27247d2c0e39f38149ab4b2ba4ca5961943315da6c4196c52516711f923",

    A2 / "summary.json":
        "2837bd227c7dc706e1fb529d511dca6374b04a5559483f287ba58150467f184b"
}


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate(values, method):

    values = np.asarray(values, dtype=np.float64)

    assert values.ndim == 1
    assert len(values) > 0
    assert np.isfinite(values).all()
    assert ((values >= 0) & (values <= 1)).all()

    if method == "max":
        return float(values.max())

    if method == "mean":
        return float(values.mean())

    if method == "top3_mean":
        return float(np.sort(values)[-3:].mean())

    raise ValueError(method)


def calculate_metrics(labels, scores):

    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)

    predicted = (scores >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels, predicted, labels=[0, 1]
    ).ravel()

    both_classes = len(np.unique(labels)) == 2

    return {
        "commits": len(labels),

        "accuracy":
            float(accuracy_score(labels, predicted)),

        "precision":
            float(precision_score(
                labels, predicted, zero_division=0
            )),

        "recall":
            float(recall_score(
                labels, predicted, zero_division=0
            )),

        "f1":
            float(f1_score(
                labels, predicted, zero_division=0
            )),

        "mcc":
            float(matthews_corrcoef(labels, predicted)),

        "roc_auc":
            float(roc_auc_score(labels, scores))
            if both_classes else None,

        "average_precision":
            float(average_precision_score(labels, scores))
            if both_classes else None,

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def infer_sequences(model, tokenizer, sequences, device):

    scores = []

    torch.cuda.synchronize(device)
    started = time.perf_counter()

    with torch.inference_mode():

        for start in range(0, len(sequences), BATCH_SIZE):

            batch = sequences[start:start + BATCH_SIZE]

            encoded = tokenizer.pad(
                {"input_ids": [list(x) for x in batch]},
                padding=True,
                return_tensors="pt"
            )

            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
            }

            logits = model(**encoded).logits

            assert logits.shape == (len(batch), 2)

            probabilities = torch.softmax(
                logits.float(), dim=-1
            )[:, 1]

            assert torch.isfinite(probabilities).all()

            scores.extend(
                probabilities.cpu().numpy().tolist()
            )

            completed = start + len(batch)

            if (
                completed % 400 == 0
                or completed == len(sequences)
            ):
                print(
                    f"Inference: {completed}/{len(sequences)}",
                    flush=True
                )

    torch.cuda.synchronize(device)

    return scores, time.perf_counter() - started


def reference_score_column(frame):

    candidates = [
        "probability_positive",
        "positive_probability",
        "probability",
        "score",
        "commit_probability",
        "aggregated_probability",
        "aggregated_score"
    ]

    found = [
        name for name in candidates
        if name in frame.columns
    ]

    if len(found) != 1:

        raise RuntimeError(
            "Cannot uniquely identify reference score column. "
            f"Columns: {frame.columns.tolist()}"
        )

    return found[0]


def compare_reference(current, reference, score_column):

    keys = ["repo", "commit_id"]

    assert not current.duplicated(keys).any()
    assert not reference.duplicated(keys).any()

    joined = current.merge(
        reference[keys + ["label", score_column]],
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_current", "_reference")
    )

    assert len(joined) == 323
    assert (joined["_merge"] == "both").all()

    assert (
        joined.label_current == joined.label_reference
    ).all()

    # Current score is always named current_score.
    a = joined["current_score"].to_numpy(dtype=float)
    b = joined[score_column].to_numpy(dtype=float)

    assert np.isfinite(a).all()
    assert np.isfinite(b).all()
    assert ((b >= 0) & (b <= 1)).all()

    differences = np.abs(a - b)

    disagreements = int(
        ((a >= THRESHOLD) != (b >= THRESHOLD)).sum()
    )

    return {
        "max_absolute_difference":
            float(differences.max()),

        "mean_absolute_difference":
            float(differences.mean()),

        "classification_disagreements":
            disagreements,

        "tolerance": TOLERANCE,

        "passed": bool(
            differences.max() <= TOLERANCE
            and disagreements == 0
        )
    }


def main():

    started = time.perf_counter()

    print("=" * 70)
    print("E11-B2: CONTROLLED FULL-PATCH INFERENCE")
    print("=" * 70)

    verify_inputs()

    for path, expected in EXPECTED.items():

        assert path.is_file(), f"Missing: {path}"
        assert sha256(path) == expected, f"Hash mismatch: {path}"

        print("PASS |", path.relative_to(ROOT))

    reach_summary = read_json(REACH / "summary.json")

    assert reach_summary["e11b1_window_count_parity"]
    assert reach_summary["heldout_test_accessed"] is False

    b1_summary = read_json(B1 / "summary.json")

    assert b1_summary["baseline_check"]["passed"]
    assert b1_summary["heldout_test_accessed"] is False

    a2_summary = read_json(A2 / "summary.json")

    assert a2_summary["stable_current_baseline"]
    assert a2_summary["heldout_test_accessed"] is False

    reach = pd.read_csv(REACH / "budget_reachability.csv")

    reference = pd.read_csv(B1 / "commit_predictions.csv")

    reference_column = reference_score_column(reference)

    print("Reference score column:", reference_column)

    assert len(reference) == 323 * 5 * 3

    val = pd.read_csv(VAL)

    assert len(val) == 323
    assert val.repo.nunique() == 63
    assert set(val.subset) == {"validation"}

    assert not val.duplicated(
        ["repo", "commit_id"]
    ).any()

    assert val.label.value_counts().to_dict() == {
        1: 164, 0: 159
    }

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    torch.set_float32_matmul_precision("highest")

    assert torch.__version__ == "2.11.0+cu128"
    assert transformers.__version__ == "5.16.1"

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL),
        local_files_only=True
    )

    assert type(tokenizer).__name__ == "RobertaTokenizer"

    assert tokenizer.bos_token_id == 0
    assert tokenizer.eos_token_id == 2
    assert tokenizer.pad_token_id == 1
    assert tokenizer.padding_side == "right"

    print("\n=== PREPROCESSING ===")

    _, capped_patches, _ = load_records(
        val, EXTRACTION, CAP
    )

    _, full_patches, _ = load_records(
        val, EXTRACTION, int(val.patch_bytes.max())
    )

    assert len(capped_patches) == len(full_patches) == 323

    preparation_started = time.perf_counter()

    prepared = []

    for i, row in enumerate(val.itertuples(index=False)):

        capped_ids = tokenizer.encode(
            capped_patches[i],
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )

        full_ids = tokenizer.encode(
            full_patches[i],
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )

        assert len(capped_ids) > 0
        assert len(full_ids) > 0

        capped_ws = windows(capped_ids, 64)
        full_ws = windows(full_ids, 64)

        if int(row.patch_bytes) <= CAP:
            assert capped_ws == full_ws

        # First-window parity is required for every commit.
        assert capped_ws[0] == full_ws[0]

        prepared.append({
            "repo": row.repo,
            "commit_id": row.commit_id,
            "label": int(row.label),
            "patch_bytes": int(row.patch_bytes),
            "byte_truncated": int(row.patch_bytes) > CAP,

            "capped_tokens": len(capped_ids),
            "full_tokens": len(full_ids),

            "capped": capped_ws,
            "full": full_ws
        })

    del capped_patches, full_patches

    preparation_seconds = (
        time.perf_counter() - preparation_started
    )

    assert sum(
        row["capped_tokens"] for row in prepared
    ) == 1466143

    assert sum(
        row["full_tokens"] for row in prepared
    ) == 5675617

    # Independently verify the reachability results.
    for budget in BUDGETS:

        expected = reach.loc[
            reach.budget == budget
        ].iloc[0]

        capped_count = sum(
            len(row["capped"][:budget])
            for row in prepared
        )

        full_count = sum(
            len(row["full"][:budget])
            for row in prepared
        )

        changed_count = sum(
            row["capped"][:budget]
            != row["full"][:budget]
            for row in prepared
        )

        assert capped_count == expected.capped_total_windows
        assert full_count == expected.full_total_windows
        assert changed_count == expected.changed_input_commits

    print("Reachability parity: PASSED")

    print("\n=== LOADING FROZEN MODEL ===")

    model, loading_info = (
        AutoModelForSequenceClassification.from_pretrained(
            str(MODEL),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            output_loading_info=True
        )
    )

    for key in [
        "missing_keys",
        "unexpected_keys",
        "mismatched_keys",
        "error_msgs"
    ]:
        assert not loading_info.get(key), (
            key, loading_info.get(key)
        )

    model = model.float().to(device).eval()

    assert model.config.num_labels == 2

    environment = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),

        "attention_implementation":
            model.config._attn_implementation,

        "float32_matmul_precision":
            torch.get_float32_matmul_precision(),

        "deterministic_algorithms":
            torch.are_deterministic_algorithms_enabled()
    }

    print(json.dumps(environment, indent=2))

    torch.cuda.reset_peak_memory_stats(device)

    # Preserve the original validation order and batch grouping.
    prefix_sequences = [
        tuple(row["capped"][0][2])
        for row in prepared
    ]

    print("\n=== BASELINE INFERENCE ===")

    prefix_scores, prefix_seconds = infer_sequences(
        model, tokenizer, prefix_sequences, device
    )

    current = val[[
        "repo", "commit_id", "label"
    ]].copy()

    current["current_score"] = prefix_scores

    baseline_reference = reference[
        (reference.budget == 1)
        & (reference.aggregation == "max")
    ].copy()

    baseline_check = compare_reference(
        current,
        baseline_reference,
        reference_column
    )

    print("\n=== E11-B1 BASELINE GATE ===")
    print(json.dumps(baseline_check, indent=2))

    assert baseline_check["passed"], (
        "Baseline verification failed. Stop interpretation."
    )

    # Reuse scores only within the same commit and exact input.
    # Keep prefix inference separate from additional windows.
    score_cache = {}

    for i, sequence in enumerate(prefix_sequences):

        score_cache[(i, sequence)] = prefix_scores[i]

    pending = {}

    for i, row in enumerate(prepared):

        for mode in MODES:

            for _, _, ids in row[mode][1:]:

                key = (i, tuple(ids))

                if key not in score_cache:
                    pending[key] = None

    pending_keys = list(pending)

    print("\n=== ADDITIONAL UNIQUE INFERENCE INPUTS ===")
    print("Unique additional inputs:", len(pending_keys))

    extra_scores, extra_seconds = infer_sequences(
        model,
        tokenizer,
        [key[1] for key in pending_keys],
        device
    )

    score_cache.update(
        zip(pending_keys, extra_scores)
    )

    window_rows = []
    commit_rows = []

    for i, row in enumerate(prepared):

        for mode in MODES:

            ws = row[mode]

            scores = [
                score_cache[(i, tuple(ids))]
                for _, _, ids in ws
            ]

            for j, (start, end, ids) in enumerate(ws):

                window_rows.append({
                    "repo": row["repo"],
                    "commit_id": row["commit_id"],
                    "label": row["label"],
                    "mode": mode,
                    "window_index": j,
                    "start_token": start,
                    "end_token": end,
                    "model_input_tokens": len(ids),
                    "score": scores[j]
                })

            for budget in BUDGETS:

                selected_ws = ws[:budget]
                selected_scores = scores[:budget]

                covered = selected_ws[-1][1]

                for method in METHODS:

                    score = aggregate(
                        selected_scores, method
                    )

                    commit_rows.append({
                        "repo": row["repo"],
                        "commit_id": row["commit_id"],
                        "label": row["label"],
                        "patch_bytes": row["patch_bytes"],

                        "byte_truncated":
                            row["byte_truncated"],

                        "mode": mode,
                        "budget": budget,
                        "aggregation": method,

                        "windows": len(selected_ws),

                        "selected_input_tokens":
                            row[f"{mode}_tokens"],

                        "full_patch_tokens":
                            row["full_tokens"],

                        "covered_selected_tokens": covered,

                        "score": score,

                        "prediction":
                            int(score >= THRESHOLD)
                    })

    commits = pd.DataFrame(commit_rows)
    window_df = pd.DataFrame(window_rows)

    assert len(commits) == 323 * 2 * 7 * 3
    assert len(window_df) == 6377 + 6439

    # Verify all 15 historical E11-B1 configurations.
    reference_checks = []

    for budget in [1, 2, 4, 8, 16]:

        for method in METHODS:

            subset = commits[
                (commits["mode"] == "capped")
                & (commits.budget == budget)
                & (commits.aggregation == method)
            ][[
                "repo", "commit_id", "label", "score"
            ]].rename(
                columns={"score": "current_score"}
            )

            historical = reference[
                (reference.budget == budget)
                & (reference.aggregation == method)
            ]

            check = compare_reference(
                subset, historical, reference_column
            )

            reference_checks.append({
                "budget": budget,
                "aggregation": method,
                **check
            })

    parity = pd.DataFrame(reference_checks)

    print("\n=== E11-B1 CONFIGURATION PARITY ===")
    print(parity.to_string(index=False))

    assert parity.passed.all(), (
        "E11-B1 score parity failed. "
        "Investigate before interpreting E11-B2."
    )

    metric_rows = []

    for mode in MODES:

        for budget in BUDGETS:

            for method in METHODS:

                group = commits[
                    (commits["mode"] == mode)
                    & (commits.budget == budget)
                    & (commits.aggregation == method)
                ]

                for subset_name, subset in [
                    ("all", group),

                    ("byte_truncated",
                     group[group.byte_truncated]),

                    ("not_byte_truncated",
                     group[~group.byte_truncated])
                ]:

                    metric_rows.append({
                        "mode": mode,
                        "budget": budget,
                        "aggregation": method,
                        "subset": subset_name,

                        **calculate_metrics(
                            subset.label, subset.score
                        )
                    })

    metrics = pd.DataFrame(metric_rows)

    assert len(metrics) == 126

    comparisons = []

    for budget in BUDGETS:

        for method in METHODS:

            group = commits[
                (commits.budget == budget)
                & (commits.aggregation == method)
            ]

            keys = ["repo", "commit_id"]

            capped = group[
                group["mode"] == "capped"
            ].set_index(keys)

            full = group[
                group["mode"] == "full"
            ].set_index(keys).reindex(capped.index)

            assert len(capped) == len(full) == 323
            assert full.score.notna().all()

            assert (
                capped.label == full.label
            ).all()

            difference = full.score - capped.score

            unchanged = ~capped.byte_truncated

            assert (
                difference[unchanged] == 0
            ).all()

            if budget <= 32:
                assert (difference == 0).all()

            y = capped.label
            a = capped.prediction
            b = full.prediction

            comparisons.append({
                "budget": budget,
                "aggregation": method,

                "changed_scores":
                    int((difference != 0).sum()),

                "mean_absolute_score_change":
                    float(difference.abs().mean()),

                "maximum_absolute_score_change":
                    float(difference.abs().max()),

                "classification_changes":
                    int((a != b).sum()),

                "fn_recovered":
                    int(((y == 1) & (a == 0) & (b == 1)).sum()),

                "tp_lost":
                    int(((y == 1) & (a == 1) & (b == 0)).sum()),

                "fp_introduced":
                    int(((y == 0) & (a == 0) & (b == 1)).sum()),

                "fp_corrected":
                    int(((y == 0) & (a == 1) & (b == 0)).sum()),

                "delta_f1":
                    float(
                        f1_score(y, b, zero_division=0)
                        - f1_score(y, a, zero_division=0)
                    )
            })

    comparison = pd.DataFrame(comparisons)

    summary = {
        "experiment": "E11-B2-controlled-fullpatch",

        "validation_commits": 323,
        "validation_repositories": 63,

        "budgets": BUDGETS,
        "aggregations": METHODS,
        "modes": MODES,

        "threshold": THRESHOLD,
        "batch_size": BATCH_SIZE,

        "maximum_sequence_length": 256,
        "window_overlap": 32,
        "window_stride": 222,

        "baseline_check": baseline_check,

        "all_e11b1_configurations_verified":
            bool(parity.passed.all()),

        "environment": environment,

        "runtime": {
            "preparation_seconds": preparation_seconds,

            "prefix_inference_seconds": prefix_seconds,

            "additional_inference_seconds": extra_seconds,

            "total_inference_seconds":
                prefix_seconds + extra_seconds,

            "unique_inference_inputs":
                len(prefix_sequences) + len(pending_keys),

            "logical_window_rows":
                len(window_df),

            "peak_gpu_allocated_mib":
                torch.cuda.max_memory_allocated(device)
                / 1024**2,

            "elapsed_seconds":
                time.perf_counter() - started
        },

        "training_performed": False,
        "heldout_test_accessed": False,

        "limitations": [
            "Validation analysis is exploratory.",
            "Dataset labels are not independently verified vulnerabilities.",
            "Byte-truncated subset contains only three negative labels.",
            "Identical inputs share scores by design.",
            "Cached inference is not an independent latency benchmark.",
            "Window scores are not calibrated localization probabilities.",
            "Extended window budgets do not guarantee full coverage."
        ],

        "reference_fingerprints": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in EXPECTED
        },

        "reachability_fingerprints": {
            name: sha256(REACH / name)
            for name in [
                "summary.json",
                "budget_reachability.csv",
                "commit_reachability.csv"
            ]
        }
    }

    assert not OUT.exists(), (
        "Output directory already exists. "
        "Inspect previous evidence before rerunning."
    )

    OUT.mkdir(parents=True)

    commits.to_csv(
        OUT / "commit_predictions.csv", index=False
    )

    window_df.to_csv(
        OUT / "window_predictions.csv", index=False
    )

    metrics.to_csv(
        OUT / "budget_metrics.csv", index=False
    )

    comparison.to_csv(
        OUT / "byte_cap_comparison.csv", index=False
    )

    parity.to_csv(
        OUT / "e11b1_reference_parity.csv", index=False
    )

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n=== OVERALL CLASSIFICATION RESULTS ===")

    print(
        metrics[metrics.subset == "all"][[
            "mode", "budget", "aggregation",
            "precision", "recall", "f1", "mcc",
            "roc_auc", "average_precision"
        ]].round(6).to_string(index=False)
    )

    print("\n=== ISOLATED BYTE-CAP EFFECT ===")
    print(comparison.round(6).to_string(index=False))

    print("\n=== FINAL SUMMARY ===")
    print(json.dumps(summary, indent=2))

    print("\nE11-B2 CONTROLLED INFERENCE PASSED")


if __name__ == "__main__":
    main()
