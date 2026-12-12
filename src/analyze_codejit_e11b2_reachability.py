
from pathlib import Path
import sys
import json
import hashlib
import time

import numpy as np
import pandas as pd

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from run_codejit_large_baselines import load_records


VAL = ROOT / "reports/codejit_train_val_v3/val_manifest.csv"

MODEL = (
    ROOT
    / "reports/codejit_graphcodebert_v3/code/code/best_model"
)

EXTRACTION = ROOT / "reports/codejit_extraction_v1"

B1 = ROOT / "reports/codejit_e11b1_multiwindow"

OUT = ROOT / "reports/codejit_e11b2_reachability"

CAP = 32768
CONTENT = 254
OVERLAP = 32
STRIDE = CONTENT - OVERLAP

BUDGETS = [1, 2, 4, 8, 16, 32, 64]


EXPECTED = {
    VAL:
        "1e284c9c6647b615fce51a9bb33a9da7112edf0fca33bdbb72d866e818ab15c1",

    MODEL / "tokenizer.json":
        "2bb1a22cfbe25b8e5a232b7fc4d7fc5073923b45724a5f813b00811bb6620f66",

    MODEL / "tokenizer_config.json":
        "aa6a8a3f069d2d98c09444ee3f9671d64c29ce647473dccd78169b10c490d359",

    B1 / "summary.json":
        "f93e3fee7fadddd0fd4ebc7373de9355dfc29377e7c27a1ab18ea32038bc199c",

    B1 / "coverage_metrics.csv":
        "3793e3129eabb7d1f2c5317a8b7fb2bdab9608030a30625f1a25f70bfdca26b4",

    B1 / "window_predictions.csv":
        "ba07a38e8b42afa18658bf5f9248eed113707c5348b3778e1fb89f4996dd96e9",

    ROOT / "src/run_codejit_large_baselines.py":
        "d19c5a05b0927298c08d82c05ea7259bcd29a30996c8b4970bc0af72d7b4a3f7"
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs():

    for path, expected in EXPECTED.items():

        assert path.is_file(), f"Missing: {path}"

        assert sha256(path) == expected, (
            f"Fingerprint mismatch: {path}"
        )

        print("PASS |", path.relative_to(ROOT))


def windows(ids, budget):

    result = []

    for i in range(budget):

        start = i * STRIDE
        end = min(start + CONTENT, len(ids))

        result.append(
            (start, end, [0] + ids[start:end] + [2])
        )

        if end >= len(ids):
            break

    return result


def common_prefix_length(a, b):

    for i, (x, y) in enumerate(zip(a, b)):

        if x != y:
            return i

    return min(len(a), len(b))


def covered_tokens(ws):

    return max(
        (end for _, end, _ in ws),
        default=0
    )


def main():

    started = time.perf_counter()

    print("=" * 70)
    print("E11-B2: FULL-PATCH TOKEN REACHABILITY")
    print("=" * 70)

    verify_inputs()

    val = pd.read_csv(VAL)

    assert len(val) == 323
    assert val.repo.nunique() == 63
    assert set(val.subset) == {"validation"}

    assert not val.duplicated(
        ["repo", "commit_id"]
    ).any()

    assert set(val.label) == {0, 1}
    assert int(val.patch_bytes.max()) == 1860169
    assert int((val.patch_bytes > CAP).sum()) == 44

    baseline = json.loads(
        (B1 / "summary.json").read_text()
    )

    assert baseline["baseline_check"]["passed"]
    assert baseline["heldout_test_accessed"] is False

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL),
        local_files_only=True
    )

    assert type(tokenizer).__name__ == "RobertaTokenizer"
    assert tokenizer.bos_token_id == 0
    assert tokenizer.eos_token_id == 2
    assert tokenizer.pad_token_id == 1

    print("\nTokenizer:", type(tokenizer).__name__)

    print("\n=== LOADING VALIDATION PATCHES ===")

    _, capped_patches, _ = load_records(
        val,
        EXTRACTION,
        CAP
    )

    _, full_patches, _ = load_records(
        val,
        EXTRACTION,
        int(val.patch_bytes.max())
    )

    assert len(capped_patches) == len(full_patches) == 323

    rows = []

    tokenization_started = time.perf_counter()

    for i, record in enumerate(val.itertuples(index=False)):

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

        assert len(full_ids) > 0

        byte_truncated = int(record.patch_bytes) > CAP

        if not byte_truncated:
            assert capped_ids == full_ids

        common = common_prefix_length(
            capped_ids,
            full_ids
        )

        for budget in BUDGETS:

            capped_ws = windows(capped_ids, budget)
            full_ws = windows(full_ids, budget)

            capped_covered = covered_tokens(capped_ws)
            full_covered = covered_tokens(full_ws)

            matched_windows = sum(
                a[2] == b[2]
                for a, b in zip(capped_ws, full_ws)
            )

            identical = (
                len(capped_ws) == len(full_ws)
                and matched_windows == len(full_ws)
            )

            if not byte_truncated:
                assert identical

            rows.append({
                "repo": record.repo,
                "commit_id": record.commit_id,
                "label": int(record.label),
                "patch_bytes": int(record.patch_bytes),
                "byte_truncated": byte_truncated,
                "budget": budget,

                "capped_tokens": len(capped_ids),
                "full_tokens": len(full_ids),
                "common_prefix_tokens": common,

                "capped_windows": len(capped_ws),
                "full_windows": len(full_ws),
                "identical_windows": matched_windows,

                "window_inputs_identical": identical,

                "capped_covered_tokens": capped_covered,
                "full_covered_tokens": full_covered,

                "full_tokens_beyond_common_prefix_reached":
                    max(0, full_covered - common),

                "capped_prefix_coverage":
                    capped_covered / max(1, len(capped_ids)),

                "full_patch_coverage":
                    full_covered / len(full_ids),

                "capped_common_prefix_coverage_of_full":
                    min(capped_covered, common) / len(full_ids),

                "full_patch_fully_covered":
                    full_covered == len(full_ids)
            })

        if (i + 1) % 25 == 0 or i + 1 == len(val):

            print(
                f"Processed {i + 1}/{len(val)} commits",
                flush=True
            )

    tokenization_seconds = (
        time.perf_counter() - tokenization_started
    )

    detail = pd.DataFrame(rows)

    assert len(detail) == 323 * len(BUDGETS)

    assert not detail.duplicated(
        ["repo", "commit_id", "budget"]
    ).any()

    summaries = []

    for budget in BUDGETS:

        group = detail[detail.budget == budget]

        affected = group[group.byte_truncated]

        changed = group[
            ~group.window_inputs_identical
        ]

        summaries.append({
            "budget": budget,

            "commits": len(group),

            "capped_total_windows":
                int(group.capped_windows.sum()),

            "full_total_windows":
                int(group.full_windows.sum()),

            "identical_input_commits":
                int(group.window_inputs_identical.sum()),

            "changed_input_commits":
                len(changed),

            "changed_positive_commits":
                int((changed.label == 1).sum()),

            "changed_negative_commits":
                int((changed.label == 0).sum()),

            "commits_reaching_beyond_common_prefix":
                int((
                    group.full_tokens_beyond_common_prefix_reached > 0
                ).sum()),

            "mean_full_patch_coverage":
                float(group.full_patch_coverage.mean()),

            "pooled_full_patch_coverage":
                float(
                    group.full_covered_tokens.sum()
                    / group.full_tokens.sum()
                ),

            "mean_affected_full_patch_coverage":
                float(affected.full_patch_coverage.mean()),

            "fully_covered_full_patches":
                int(group.full_patch_fully_covered.sum())
        })

    summary_df = pd.DataFrame(summaries)

    # Independently reproduce the E11-B1 window counts.
    b1_coverage = pd.read_csv(
        B1 / "coverage_summary.csv"
    )

    for budget in [1, 2, 4, 8, 16]:

        expected = int(
            b1_coverage.loc[
                b1_coverage.budget == budget,
                "total_windows"
            ].iloc[0]
        )

        observed = int(
            summary_df.loc[
                summary_df.budget == budget,
                "capped_total_windows"
            ].iloc[0]
        )

        assert observed == expected, (
            f"E11-B1 window-count mismatch at budget {budget}"
        )

    print("\nE11-B1 window-count parity: PASSED")

    unique = detail[detail.budget == 1]

    summary = {
        "experiment": "E11-B2-token-reachability",

        "validation_commits": 323,
        "validation_repositories": 63,

        "byte_truncated_commits": 44,

        "tokenizer_class": type(tokenizer).__name__,

        "budgets": BUDGETS,

        "original_byte_cap": CAP,

        "capped_total_tokens":
            int(unique.capped_tokens.sum()),

        "full_total_tokens":
            int(unique.full_tokens.sum()),

        "maximum_full_patch_tokens":
            int(unique.full_tokens.max()),

        "capped_tokenization_is_full_prefix_commits":
            int((
                unique.common_prefix_tokens
                == unique.capped_tokens
            ).sum()),

        "tokenization_and_window_analysis_seconds":
            tokenization_seconds,

        "elapsed_seconds":
            time.perf_counter() - started,

        "e11b1_window_count_parity": True,

        "model_inference_performed": False,
        "training_performed": False,
        "heldout_test_accessed": False,

        "limitations": [
            "Token reachability is not vulnerability localization.",
            "Byte truncation can change tokenization near the boundary.",
            "Common-prefix divergence is not exact byte-offset mapping.",
            "Window-count parity alone does not establish score parity.",
            "Validation analysis is exploratory."
        ],

        "input_fingerprints": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in EXPECTED
        }
    }

    OUT.mkdir(parents=True, exist_ok=True)

    detail.to_csv(
        OUT / "commit_reachability.csv",
        index=False
    )

    summary_df.to_csv(
        OUT / "budget_reachability.csv",
        index=False
    )

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n=== REACHABILITY RESULTS ===")

    print(
        summary_df.round(6).to_string(index=False)
    )

    print("\n=== EXPERIMENT SUMMARY ===")

    print(json.dumps(summary, indent=2))

    print("\nE11-B2 REACHABILITY ANALYSIS PASSED")


if __name__ == "__main__":
    main()
