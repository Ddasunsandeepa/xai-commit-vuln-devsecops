import hashlib
import json
import subprocess
import time

from pathlib import Path

import numpy as np
import pandas as pd

from transformers import AutoTokenizer

from analyze_codejit_e11c1_changed_line_coverage import (
    ROOT,
    MODEL,
    MANIFEST,
    EXTRACTION,
    BYTE_CAP,
    CONTENT,
    STRIDE,
    BUDGETS,
    verify_inputs,
    parse_changed_lines,
    encode_offsets,
    map_changed_lines,
    load_records
)

REFERENCE = (
    ROOT
    / "reports/codejit_e11c1_changed_line_coverage"
)

OUT = (
    ROOT
    / "reports/codejit_e11c2_uniform_selection"
)

METHODS = (
    "contiguous",
    "uniform"
)

def candidate_windows(token_count):

    assert token_count >= 0

    windows = []

    start = 0

    while True:

        end = min(
            start + CONTENT,
            token_count
        )

        windows.append((start, end))

        if end >= token_count:
            break

        start += STRIDE

    return windows


def select_contiguous(windows, budget):

    assert budget >= 1

    count = min(
        budget,
        len(windows)
    )

    return list(range(count))


def select_uniform(windows, budget):

    assert budget >= 1

    n = len(windows)

    count = min(budget, n)

    if count == 1:
        return [0]

    if count == n:
        return list(range(n))

    indices = [
        (i * (n - 1)) // (count - 1)
        for i in range(count)
    ]

    assert len(indices) == count
    assert len(set(indices)) == count
    assert indices == sorted(indices)

    assert indices[0] == 0
    assert indices[-1] == n - 1

    return indices

def ratio(numerator, denominator):

    if denominator == 0:
        return None

    return float(numerator / denominator)


def measure_selection(
    lines,
    mapped,
    token_count,
    candidates,
    selected
):

    mask = np.zeros(
        token_count,
        dtype=bool
    )

    processed_tokens = 0

    for index in selected:

        start, end = candidates[index]

        mask[start:end] = True

        processed_tokens += end - start

    mapped_lines = 0
    partial_lines = 0
    complete_lines = 0

    mapped_hunks = set()
    mapped_files = set()

    reached_hunks = set()
    reached_files = set()

    for line, indices in zip(lines, mapped):

        if len(indices) == 0:
            continue

        mapped_lines += 1

        hunk = (
            line.file_index,
            line.hunk_index
        )

        mapped_hunks.add(hunk)
        mapped_files.add(line.file_index)

        visible = mask[indices]

        if visible.any():

            partial_lines += 1

            reached_hunks.add(hunk)
            reached_files.add(line.file_index)

        if visible.all():

            complete_lines += 1

    covered_tokens = int(mask.sum())

    assert complete_lines <= partial_lines
    assert partial_lines <= mapped_lines

    assert covered_tokens <= token_count
    assert covered_tokens <= processed_tokens

    return {
        "actual_windows": len(selected),
        "total_tokens": token_count,
        "covered_tokens": covered_tokens,
        "processed_content_tokens": processed_tokens,

        "mapped_changed_lines": mapped_lines,
        "partial_changed_lines": partial_lines,
        "complete_changed_lines": complete_lines,

        "mapped_hunks": len(mapped_hunks),
        "reached_hunks": len(reached_hunks),

        "mapped_files": len(mapped_files),
        "reached_files": len(reached_files),

        "token_coverage": ratio(
            covered_tokens,
            token_count
        ),

        "partial_line_coverage": ratio(
            partial_lines,
            mapped_lines
        ),

        "complete_line_coverage": ratio(
            complete_lines,
            mapped_lines
        ),

        "hunk_coverage": ratio(
            len(reached_hunks),
            len(mapped_hunks)
        ),

        "file_coverage": ratio(
            len(reached_files),
            len(mapped_files)
        )
    }


def aggregate(results):

    output = []

    measures = [
        (
            "token",
            "covered_tokens",
            "total_tokens"
        ),
        (
            "partial_line",
            "partial_changed_lines",
            "mapped_changed_lines"
        ),
        (
            "complete_line",
            "complete_changed_lines",
            "mapped_changed_lines"
        ),
        (
            "hunk",
            "reached_hunks",
            "mapped_hunks"
        ),
        (
            "file",
            "reached_files",
            "mapped_files"
        )
    ]

    for (method, budget), group in results.groupby(
        ["method", "budget"]
    ):

        subsets = {
            "all": group,

            "byte_truncated":
                group[group["byte_truncated"]],

            "not_byte_truncated":
                group[~group["byte_truncated"]]
        }

        for subset, data in subsets.items():

            row = {
                "method": method,
                "budget": int(budget),
                "subset": subset,

                "commits": len(data),

                "repositories":
                    data["repo"].nunique(),

                "total_windows":
                    int(data["actual_windows"].sum()),

                "processed_content_tokens":
                    int(
                        data[
                            "processed_content_tokens"
                        ].sum()
                    ),

                "unique_covered_tokens":
                    int(data["covered_tokens"].sum())
            }

            for name, numerator, denominator in measures:

                values = data[f"{name}_coverage"]

                row[f"mean_{name}_coverage"] = (
                    float(values.mean())
                    if values.notna().any()
                    else None
                )

                row[f"pooled_{name}_coverage"] = ratio(
                    int(data[numerator].sum()),
                    int(data[denominator].sum())
                )

            output.append(row)

    return pd.DataFrame(output)


def verify_contiguous_reference(results):

    reference = pd.read_csv(
        REFERENCE / "commit_coverage.csv"
    )

    reference = reference[
        reference["mode"] == "full"
    ].copy()

    observed = results[
        results["method"] == "contiguous"
    ].copy()

    keys = [
        "repo",
        "commit_id",
        "budget"
    ]

    columns = [
        "label",
        "actual_windows",
        "total_tokens",
        "covered_tokens",
        "mapped_changed_lines",
        "partial_changed_lines",
        "complete_changed_lines",
        "mapped_hunks",
        "reached_hunks",
        "mapped_files",
        "reached_files"
    ]

    paired = observed[
        keys + columns
    ].merge(
        reference[keys + columns],
        on=keys,
        how="outer",
        suffixes=("_new", "_reference"),
        validate="one_to_one",
        indicator=True
    )

    assert len(paired) == 323 * len(BUDGETS)

    assert paired["_merge"].eq("both").all()

    for column in columns:

        matches = paired[
            f"{column}_new"
        ].eq(
            paired[f"{column}_reference"]
        )

        assert matches.all(), (
            column,
            int((~matches).sum())
        )

    print(
        "E11-C1 CONTIGUOUS REFERENCE PARITY PASSED",
        flush=True
    )

    return len(paired)


def compare_methods(results):

    keys = [
        "repo",
        "commit_id",
        "budget"
    ]

    baseline = results[
        results["method"] == "contiguous"
    ]

    alternative = results[
        results["method"] == "uniform"
    ]

    paired = baseline.merge(
        alternative,
        on=keys,
        suffixes=("_contiguous", "_uniform"),
        validate="one_to_one"
    )

    assert len(paired) == 323 * len(BUDGETS)

    for column in [
        "actual_windows",
        "total_tokens",
        "mapped_changed_lines",
        "mapped_hunks",
        "mapped_files",
        "label",
        "byte_truncated"
    ]:

        assert paired[
            f"{column}_contiguous"
        ].eq(
            paired[f"{column}_uniform"]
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
            paired[f"{column}_uniform"]
            - paired[f"{column}_contiguous"]
        )

    one_window = paired[
        paired["budget"] == 1
    ]

    assert one_window[
        "selected_indices_contiguous"
    ].eq(
        one_window["selected_indices_uniform"]
    ).all()

    print(
        "MATCHED PER-COMMIT WINDOW COUNTS VERIFIED",
        flush=True
    )

    return paired


def main():

    started = time.perf_counter()

    assert not OUT.exists()

    verify_inputs()

    previous = json.loads(
        (REFERENCE / "summary.json").read_text()
    )

    assert previous["parser_failures"] == 0
    assert previous["offset_token_id_parity"]
    assert previous["window_workload_parity"]
    assert previous["heldout_test_accessed"] is False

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

    assert len(patches) == len(val)

    rows = []
    selection_rows = []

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

        candidates = candidate_windows(
            len(ids)
        )

        for budget in BUDGETS:

            selections = {
                "contiguous": select_contiguous(
                    candidates,
                    budget
                ),

                "uniform": select_uniform(
                    candidates,
                    budget
                )
            }

            assert len(
                selections["contiguous"]
            ) == len(
                selections["uniform"]
            )

            for method, selected in selections.items():

                metrics = measure_selection(
                    lines,
                    mapped,
                    len(ids),
                    candidates,
                    selected
                )

                metrics.update({
                    "repo": record.repo,
                    "commit_id": record.commit_id,
                    "label": int(record.label),

                    "patch_bytes":
                        int(record.patch_bytes),

                    "byte_truncated":
                        int(record.patch_bytes) > BYTE_CAP,

                    "method": method,
                    "budget": budget,

                    "candidate_windows":
                        len(candidates),

                    "selected_indices":
                        json.dumps(selected)
                })

                rows.append(metrics)

                for rank, index in enumerate(selected):

                    start, end = candidates[index]

                    # Hash exact model input token IDs.
                    # No raw patch content is stored.

                    model_ids = [
                        tokenizer.bos_token_id
                    ] + ids[start:end] + [
                        tokenizer.eos_token_id
                    ]

                    digest = hashlib.sha256(
                        np.asarray(
                            model_ids,
                            dtype="<i8"
                        ).tobytes()
                    ).hexdigest()

                    selection_rows.append({
                        "repo": record.repo,
                        "commit_id": record.commit_id,

                        "method": method,
                        "budget": budget,

                        "selection_rank": rank,
                        "candidate_index": index,

                        "token_start": start,
                        "token_end": end,

                        "model_token_count":
                            len(model_ids),

                        "input_ids_sha256":
                            digest
                    })

        if (i + 1) % 25 == 0 or i + 1 == len(val):

            print(
                f"Processed {i + 1}/{len(val)}",
                flush=True
            )

    results = pd.DataFrame(rows)

    assert len(results) == 4522

    assert not results.duplicated([
        "repo",
        "commit_id",
        "method",
        "budget"
    ]).any()

    parity_rows = verify_contiguous_reference(
        results
    )

    paired = compare_methods(results)

    metrics = aggregate(results)

    assert len(metrics) == 42

    selections = pd.DataFrame(selection_rows)

    assert len(selections) == int(
        results["actual_windows"].sum()
    )

    assert not selections.duplicated([
        "repo",
        "commit_id",
        "method",
        "budget",
        "candidate_index"
    ]).any()

    OUT.mkdir(
        parents=True,
        exist_ok=False
    )

    results.to_csv(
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

    selections.to_csv(
        OUT / "window_selections.csv",
        index=False
    )

    summary = {
        "experiment": "E11-C2",

        "validation_commits": len(val),

        "validation_repositories":
            val["repo"].nunique(),

        "heldout_test_accessed": False,
        "training_performed": False,
        "model_inference_performed": False,

        "methods": list(METHODS),
        "budgets": list(BUDGETS),

        "content_tokens": CONTENT,
        "stride": STRIDE,

        "coverage_rows": len(results),
        "aggregate_rows": len(metrics),
        "paired_rows": len(paired),
        "logical_window_rows": len(selections),

        "contiguous_reference_parity": True,
        "contiguous_reference_rows": parity_rows,

        "matched_per_commit_window_counts": True,

        "uniform_policy":
            "First window at budget one; "
            "otherwise integer-spaced candidate indices "
            "including first and last windows.",

        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True
        ).strip(),

        "elapsed_seconds":
            time.perf_counter() - started,

        "limitations": [
            "Window counts are matched, but actual "
            "processed token counts can differ.",

            "Coverage does not establish vulnerability "
            "localization or classification improvement.",

            "Uniform selections are not necessarily "
            "nested across budgets.",

            "Development validation results are exploratory."
        ]
    }

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n=== SUMMARY ===")

    print(json.dumps(summary, indent=2))

    print("\nE11-C2 EXECUTION COMPLETE")


if __name__ == "__main__":
    main()
