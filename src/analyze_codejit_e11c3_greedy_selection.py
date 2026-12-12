import hashlib
import json
import time
import subprocess

import numpy as np
import pandas as pd

from transformers import AutoTokenizer

from analyze_codejit_e11c2_uniform_selection import (
    ROOT,
    MODEL,
    MANIFEST,
    EXTRACTION,
    BYTE_CAP,
    BUDGETS,
    verify_inputs,
    parse_changed_lines,
    encode_offsets,
    map_changed_lines,
    load_records,
    candidate_windows,
    measure_selection,
    aggregate
)

from codejit_greedy_window_selection import (
    build_candidate_memberships,
    greedy_order
)

REFERENCE = (
    ROOT / "reports/codejit_e11c2_uniform_selection"
)

OUT = (
    ROOT / "reports/codejit_e11c3_greedy_selection"
)

PINS = {
    "src/analyze_codejit_e11c2_uniform_selection.py":
        "bf01580346c54a42513f1b00975035a55d1782b33df4cb89d9f69d4ae230eb10",

    "reports/codejit_e11c2_uniform_selection/summary.json":
        "4c6ee2eb7282d56895798bb1b0f795c9516be5617abe954def783b5cef7baa93",

    "reports/codejit_e11c2_uniform_selection/commit_coverage.csv":
        "6ec05fcd34b980df8eba67aafaffc2e1eb8fb256cc1fbf30fc4a10887a86c788",

    "reports/codejit_e11c2_uniform_selection/window_selections.csv":
        "a7c67f8aa4f6c0e4ac84801eb97dc582dc2fa0117086b92305a5950c377ecd4e"
}


def verify_reference():

    for relative, expected in PINS.items():

        actual = hashlib.sha256(
            (ROOT / relative).read_bytes()
        ).hexdigest()

        assert actual == expected, relative

        print("PASS |", relative, flush=True)

    summary = json.loads(
        (REFERENCE / "summary.json").read_text()
    )

    assert summary["contiguous_reference_parity"]
    assert summary["matched_per_commit_window_counts"]
    assert summary["heldout_test_accessed"] is False


def main():

    started = time.perf_counter()

    assert not OUT.exists()

    verify_inputs()
    verify_reference()

    val = pd.read_csv(MANIFEST)

    assert len(val) == 323
    assert val["repo"].nunique() == 63

    assert set(val["subset"]).issubset(
        {"val", "validation"}
    )

    assert not val.duplicated(
        ["repo", "commit_id"]
    ).any()

    assert val["label"].value_counts().to_dict() == {
        1: 164,
        0: 159
    }

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL),
        local_files_only=True,
        trust_remote_code=False
    )

    assert tokenizer.is_fast

    assert (
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
        tokenizer.pad_token_id
    ) == (0, 2, 1)

    _, patches, _ = load_records(
        val,
        EXTRACTION,
        int(val["patch_bytes"].max())
    )

    assert len(patches) == 323

    rows = []
    selections = []
    traces = []

    selection_seconds = 0.0

    for i, record in enumerate(
        val.itertuples(index=False)
    ):

        patch = patches[i]

        lines = parse_changed_lines(patch)

        ids, offsets = encode_offsets(
            tokenizer,
            patch
        )

        mapped = map_changed_lines(
            lines,
            offsets
        )

        candidates = candidate_windows(len(ids))

        t0 = time.perf_counter()

        lm, hm, fm = build_candidate_memberships(
            lines,
            mapped,
            candidates
        )

        order, trace = greedy_order(
            candidates,
            lm,
            hm,
            fm,
            max_budget=max(BUDGETS)
        )

        selection_seconds += time.perf_counter() - t0

        for entry in trace:

            traces.append({
                "repo": record.repo,
                "commit_id": record.commit_id,
                **entry
            })

        previous = None

        for budget in BUDGETS:

            selected = order[:min(budget, len(order))]

            assert selected[0] == 0

            metrics = measure_selection(
                lines,
                mapped,
                len(ids),
                candidates,
                selected
            )

            # Verify the greedy trace against the
            # independent coverage measurement.

            prefix = trace[:len(selected)]

            assert sum(
                x["new_lines"] for x in prefix
            ) == metrics["partial_changed_lines"]

            assert sum(
                x["new_hunks"] for x in prefix
            ) == metrics["reached_hunks"]

            assert sum(
                x["new_files"] for x in prefix
            ) == metrics["reached_files"]

            assert sum(
                x["new_tokens"] for x in prefix
            ) == metrics["covered_tokens"]

            if previous is not None:

                for column in [
                    "covered_tokens",
                    "partial_changed_lines",
                    "complete_changed_lines",
                    "reached_hunks",
                    "reached_files"
                ]:

                    assert (
                        metrics[column]
                        >= previous[column]
                    ), column

            previous = metrics.copy()

            metrics.update({
                "repo": record.repo,
                "commit_id": record.commit_id,
                "label": int(record.label),

                "patch_bytes":
                    int(record.patch_bytes),

                "byte_truncated":
                    int(record.patch_bytes) > BYTE_CAP,

                "method": "greedy",
                "budget": budget,

                "candidate_windows":
                    len(candidates),

                "selected_indices":
                    json.dumps(selected)
            })

            rows.append(metrics)

            for rank, index in enumerate(selected):

                start, end = candidates[index]

                model_ids = (
                    [tokenizer.bos_token_id]
                    + ids[start:end]
                    + [tokenizer.eos_token_id]
                )

                digest = hashlib.sha256(
                    np.asarray(
                        model_ids,
                        dtype="<i8"
                    ).tobytes()
                ).hexdigest()

                selections.append({
                    "repo": record.repo,
                    "commit_id": record.commit_id,
                    "method": "greedy",
                    "budget": budget,
                    "selection_rank": rank,
                    "candidate_index": index,
                    "token_start": start,
                    "token_end": end,
                    "model_token_count": len(model_ids),
                    "input_ids_sha256": digest
                })

        if (i + 1) % 25 == 0 or i + 1 == len(val):

            print(
                f"Processed {i + 1}/{len(val)}",
                flush=True
            )

    greedy = pd.DataFrame(rows)

    assert len(greedy) == 2261

    baseline = pd.read_csv(
        REFERENCE / "commit_coverage.csv"
    )

    assert len(baseline) == 4522

    combined = pd.concat(
        [baseline, greedy],
        ignore_index=True
    )

    assert len(combined) == 6783

    keys = [
        "repo",
        "commit_id",
        "budget"
    ]

    assert not combined.duplicated(
        keys + ["method"]
    ).any()

    comparisons = []

    for method in ["contiguous", "uniform"]:

        reference = baseline[
            baseline["method"] == method
        ]

        paired = greedy.merge(
            reference,
            on=keys,
            how="outer",
            suffixes=("_greedy", "_reference"),
            validate="one_to_one",
            indicator=True
        )

        assert len(paired) == 2261
        assert paired["_merge"].eq("both").all()

        for column in [
            "actual_windows",
            "total_tokens",
            "mapped_changed_lines",
            "mapped_hunks",
            "mapped_files",
            "candidate_windows",
            "label",
            "patch_bytes",
            "byte_truncated"
        ]:

            assert paired[
                f"{column}_greedy"
            ].eq(
                paired[f"{column}_reference"]
            ).all(), column

        for column in [
            "token_coverage",
            "partial_line_coverage",
            "complete_line_coverage",
            "hunk_coverage",
            "file_coverage",
            "processed_content_tokens",
            "covered_tokens"
        ]:

            paired[f"delta_{column}"] = (
                paired[f"{column}_greedy"]
                - paired[f"{column}_reference"]
            )

        one = paired[paired["budget"] == 1]

        assert one["selected_indices_greedy"].eq(
            one["selected_indices_reference"]
        ).all()

        exhausted = paired[
            paired["actual_windows_greedy"]
            == paired["candidate_windows_greedy"]
        ]

        for column in [
            "covered_tokens",
            "partial_changed_lines",
            "complete_changed_lines",
            "reached_hunks",
            "reached_files"
        ]:

            assert exhausted[
                f"{column}_greedy"
            ].eq(
                exhausted[f"{column}_reference"]
            ).all(), column

        paired["reference_method"] = method

        comparisons.append(
            paired.drop(columns="_merge")
        )

    paired = pd.concat(
        comparisons,
        ignore_index=True
    )

    assert len(paired) == 4522

    metrics = aggregate(combined)

    assert len(metrics) == 63

    selection_df = pd.DataFrame(selections)

    assert len(selection_df) == 17922

    assert len(selection_df) == int(
        greedy["actual_windows"].sum()
    )

    assert not selection_df.duplicated([
        "repo",
        "commit_id",
        "budget",
        "candidate_index"
    ]).any()

    # Verify exact model input hashes whenever
    # greedy and previous methods share a window.

    old_selections = pd.read_csv(
        REFERENCE / "window_selections.csv"
    )

    hash_keys = [
        "repo",
        "commit_id",
        "candidate_index"
    ]

    old_unique = old_selections[
        hash_keys + ["input_ids_sha256"]
    ].drop_duplicates()

    assert not old_unique.duplicated(
        hash_keys
    ).any()

    new_unique = selection_df[
        hash_keys + ["input_ids_sha256"]
    ].drop_duplicates()

    assert not new_unique.duplicated(
        hash_keys
    ).any()

    shared = new_unique.merge(
        old_unique,
        on=hash_keys,
        suffixes=("_new", "_old"),
        validate="one_to_one"
    )

    assert len(shared) >= 323

    assert shared["input_ids_sha256_new"].eq(
        shared["input_ids_sha256_old"]
    ).all()

    trace_df = pd.DataFrame(traces)

    assert len(trace_df) == 6439

    OUT.mkdir(
        parents=True,
        exist_ok=False
    )

    greedy.to_csv(
        OUT / "commit_coverage.csv",
        index=False
    )

    metrics.to_csv(
        OUT / "budget_coverage.csv",
        index=False
    )

    paired.to_csv(
        OUT / "paired_comparison.csv",
        index=False
    )

    selection_df.to_csv(
        OUT / "window_selections.csv",
        index=False
    )

    trace_df.to_csv(
        OUT / "greedy_selection_trace.csv",
        index=False
    )

    summary = {
        "experiment": "E11-C3",

        "validation_commits": len(val),
        "validation_repositories": val["repo"].nunique(),

        "heldout_test_accessed": False,
        "training_performed": False,
        "model_inference_performed": False,

        "methods": [
            "contiguous",
            "uniform",
            "greedy"
        ],

        "budgets": list(BUDGETS),

        "greedy_policy": {
            "anchor": "first_candidate",
            "objectives_in_order": [
                "new_changed_lines",
                "new_hunks",
                "new_files",
                "new_content_tokens",
                "lowest_candidate_index"
            ]
        },

        "greedy_coverage_rows": len(greedy),
        "combined_coverage_rows": len(combined),
        "aggregate_rows": len(metrics),
        "paired_rows": len(paired),

        "logical_window_rows": len(selection_df),
        "greedy_trace_rows": len(trace_df),

        "matched_per_commit_window_counts": True,
        "nested_coverage_verification": True,
        "trace_coverage_parity": True,
        "budget_one_parity": True,
        "exhausted_candidate_parity": True,

        "shared_window_input_hash_parity": True,
        "shared_unique_windows": len(shared),

        "membership_and_selection_seconds":
            selection_seconds,

        "elapsed_seconds":
            time.perf_counter() - started,

        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True
        ).strip(),

        "limitations": [
            "Greedy selection is not globally optimal.",
            "Partial changed-line coverage is the primary objective.",
            "Structural coverage does not establish classification improvement.",
            "Equal window counts do not imply equal token counts or runtime.",
            "Selection timing excludes parsing and tokenization.",
            "Development validation findings are exploratory."
        ]
    }

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n=== E11-C3 SUMMARY ===")

    print(json.dumps(summary, indent=2))

    print("\nE11-C3 EXECUTION COMPLETE")


if __name__ == "__main__":
    main()
