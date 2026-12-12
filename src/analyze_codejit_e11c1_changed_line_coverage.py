import hashlib
import inspect
import json
import re
import subprocess
import time

from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd

from transformers import AutoTokenizer

from run_codejit_large_baselines import load_records

ROOT = Path(__file__).resolve().parents[1]

REPORT = ROOT / "reports/codejit_e11c1_changed_line_coverage"

MODEL = (
    ROOT
    / "reports/codejit_graphcodebert_v3/code/code/best_model"
)

MANIFEST = (
    ROOT
    / "reports/codejit_train_val_v3/val_manifest.csv"
)

EXTRACTION = ROOT / "reports/codejit_extraction_v1"

B2 = ROOT / "reports/codejit_e11b2_fullpatch"

REACH = ROOT / "reports/codejit_e11b2_reachability"

BUDGETS = (1, 2, 4, 8, 16, 32, 64)

BYTE_CAP = 32768
CONTENT = 254
OVERLAP = 32
STRIDE = CONTENT - OVERLAP

HUNK_HEADER = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? "
    r"\+(\d+)(?:,(\d+))? @@"
)

EXPECTED_HASHES = {
    "reports/codejit_train_val_v3/val_manifest.csv":
        "1e284c9c6647b615fce51a9bb33a9da7112edf0fca33bdbb72d866e818ab15c1",

    "reports/codejit_graphcodebert_v3/code/code/best_model/tokenizer.json":
        "2bb1a22cfbe25b8e5a232b7fc4d7fc5073923b45724a5f813b00811bb6620f66",

    "reports/codejit_graphcodebert_v3/code/code/best_model/tokenizer_config.json":
        "aa6a8a3f069d2d98c09444ee3f9671d64c29ce647473dccd78169b10c490d359",

    "src/run_codejit_large_baselines.py":
        "d19c5a05b0927298c08d82c05ea7259bcd29a30996c8b4970bc0af72d7b4a3f7"
}


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def verify_inputs():

    for relative, expected in EXPECTED_HASHES.items():

        path = ROOT / relative

        assert path.is_file(), relative
        assert sha256(path) == expected, relative

        print("PASS |", relative, flush=True)

    summary = json.loads(
        (B2 / "summary.json").read_text()
    )

    assert summary["baseline_check"]["passed"]
    assert summary["all_e11b1_configurations_verified"]
    assert summary["heldout_test_accessed"] is False
    assert summary["training_performed"] is False

    return summary

@dataclass(frozen=True)
class ChangedLine:

    file_index: int
    hunk_index: int
    patch_line: int
    kind: str

    char_start: int
    char_end: int

    old_line: int | None
    new_line: int | None

def parse_changed_lines(patch):

    results = []

    file_index = -1
    hunk_index = -1

    old_remaining = 0
    new_remaining = 0

    old_line = 0
    new_line = 0

    active = False
    offset = 0

    for patch_line, raw_line in enumerate(
        re.findall(r"[^\n]*\n|[^\n]+$", patch),
        start=1
    ):

        start = offset
        offset += len(raw_line)

        line = raw_line.rstrip("\r\n")

        if line.startswith("diff --git "):

            assert not active, (
                "Incomplete hunk before file boundary"
            )

            file_index += 1
            hunk_index = -1
            continue

        if line.startswith("@@@"):
            raise ValueError(
                "Combined diff is not supported"
            )

        match = HUNK_HEADER.match(line)

        if match:

            assert not active, (
                "Incomplete previous hunk"
            )

            assert file_index >= 0

            hunk_index += 1

            old_line = int(match.group(1))
            new_line = int(match.group(3))

            old_remaining = (
                int(match.group(2))
                if match.group(2) is not None
                else 1
            )

            new_remaining = (
                int(match.group(4))
                if match.group(4) is not None
                else 1
            )

            active = bool(
                old_remaining or new_remaining
            )

            continue

        if line == r"\ No newline at end of file":
            continue

        if not active:
            continue

        if line.startswith("+"):

            assert new_remaining > 0

            results.append(
                ChangedLine(
                    file_index=file_index,
                    hunk_index=hunk_index,
                    patch_line=patch_line,
                    kind="addition",
                    char_start=start + 1,
                    char_end=start + len(line),
                    old_line=None,
                    new_line=new_line
                )
            )

            new_line += 1
            new_remaining -= 1

        elif line.startswith("-"):

            assert old_remaining > 0

            results.append(
                ChangedLine(
                    file_index=file_index,
                    hunk_index=hunk_index,
                    patch_line=patch_line,
                    kind="deletion",
                    char_start=start + 1,
                    char_end=start + len(line),
                    old_line=old_line,
                    new_line=None
                )
            )

            old_line += 1
            old_remaining -= 1

        elif line.startswith(" "):

            assert old_remaining > 0
            assert new_remaining > 0

            old_line += 1
            new_line += 1

            old_remaining -= 1
            new_remaining -= 1

        else:

            raise ValueError(
                f"Unexpected hunk content at "
                f"patch line {patch_line}"
            )

        active = bool(
            old_remaining or new_remaining
        )

    assert not active, "Incomplete final hunk"

    return results

def build_windows(token_count, budget):

    assert token_count >= 0
    assert budget in BUDGETS

    windows = []

    for index in range(budget):

        start = index * STRIDE
        end = min(start + CONTENT, token_count)

        if index > 0 and start >= token_count:
            break

        windows.append((start, end))

        if end >= token_count:
            break

    return windows


def encode_offsets(tokenizer, patch):

    encoded = tokenizer(
        patch,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False
    )

    ids = encoded["input_ids"]

    offsets = np.asarray(
        encoded["offset_mapping"],
        dtype=np.int64
    ).reshape(-1, 2)

    original_ids = tokenizer.encode(
        patch,
        add_special_tokens=False,
        truncation=False,
        verbose=False
    )

    assert ids == original_ids

    assert len(ids) == len(offsets)

    if len(offsets):

        assert np.all(offsets[:, 0] >= 0)
        assert np.all(offsets[:, 1] <= len(patch))
        assert np.all(offsets[:, 0] <= offsets[:, 1])

    return ids, offsets


def map_changed_lines(lines, offsets):

    """
    Map each changed line to every token whose non-empty
    character span overlaps that line's content.

    Diff markers and line terminators are excluded.

    Empty changed lines remain structurally counted but
    are excluded from mapped-content coverage denominators.
    """

    starts = offsets[:, 0]
    ends = offsets[:, 1]

    valid = ends > starts

    monotonic = (
        np.all(starts[1:] >= starts[:-1])
        and np.all(ends[1:] >= ends[:-1])
    )

    mapped = []

    for line in lines:

        a = line.char_start
        b = line.char_end

        if a == b:

            mapped.append(
                np.empty(0, dtype=np.int64)
            )

            continue

        if monotonic:

            left = np.searchsorted(
                ends, a, side="right"
            )

            right = np.searchsorted(
                starts, b, side="left"
            )

            indices = np.arange(
                left, right, dtype=np.int64
            )

            indices = indices[valid[indices]]

        else:

            indices = np.flatnonzero(
                valid
                & (starts < b)
                & (ends > a)
            )

        mapped.append(indices)

    return mapped


def ratio(numerator, denominator):

    if denominator == 0:
        return None

    return float(numerator / denominator)


def measure_coverage(
    lines,
    mapped,
    token_count,
    budget
):

    windows = build_windows(
        token_count, budget
    )

    covered = np.zeros(
        token_count,
        dtype=bool
    )

    for start, end in windows:

        covered[start:end] = True

    mapped_count = 0
    partial_count = 0
    complete_count = 0

    mapped_additions = 0
    mapped_deletions = 0

    partial_additions = 0
    partial_deletions = 0

    complete_additions = 0
    complete_deletions = 0

    all_hunks = set()
    all_files = set()

    reached_hunks = set()
    reached_files = set()

    for line, indices in zip(lines, mapped):

        if len(indices) == 0:
            continue

        mapped_count += 1

        hunk = (
            line.file_index,
            line.hunk_index
        )

        all_hunks.add(hunk)
        all_files.add(line.file_index)

        if line.kind == "addition":
            mapped_additions += 1
        else:
            mapped_deletions += 1

        selected = covered[indices]

        partial = bool(selected.any())
        complete = bool(selected.all())

        if partial:

            partial_count += 1

            reached_hunks.add(hunk)
            reached_files.add(line.file_index)

            if line.kind == "addition":
                partial_additions += 1
            else:
                partial_deletions += 1

        if complete:

            complete_count += 1

            if line.kind == "addition":
                complete_additions += 1
            else:
                complete_deletions += 1

    unique_tokens = int(covered.sum())

    assert complete_count <= partial_count
    assert partial_count <= mapped_count
    assert mapped_count <= len(lines)

    return {
        "budget": budget,
        "actual_windows": len(windows),
        "total_tokens": token_count,
        "covered_tokens": unique_tokens,

        "token_coverage":
            ratio(unique_tokens, token_count),

        "total_changed_lines": len(lines),
        "mapped_changed_lines": mapped_count,

        "unmapped_changed_lines":
            len(lines) - mapped_count,

        "partial_changed_lines": partial_count,
        "complete_changed_lines": complete_count,

        "partial_line_coverage":
            ratio(partial_count, mapped_count),

        "complete_line_coverage":
            ratio(complete_count, mapped_count),

        "mapped_additions": mapped_additions,
        "mapped_deletions": mapped_deletions,

        "partial_additions": partial_additions,
        "partial_deletions": partial_deletions,

        "complete_additions": complete_additions,
        "complete_deletions": complete_deletions,

        "mapped_hunks": len(all_hunks),
        "reached_hunks": len(reached_hunks),

        "hunk_coverage":
            ratio(len(reached_hunks), len(all_hunks)),

        "mapped_files": len(all_files),
        "reached_files": len(reached_files),

        "file_coverage":
            ratio(len(reached_files), len(all_files))
    }


def self_test():

    for length in [
        0, 1, 254, 255, 476,
        477, 920, 3584, 10000
    ]:

        for budget in BUDGETS:

            windows = build_windows(length, budget)

            selected = set()

            for a, b in windows:
                selected.update(range(a, b))

            expected = min(
                length,
                CONTENT + (budget - 1) * STRIDE
            )

            assert len(selected) == expected

    # A line crossing a window boundary.
    line = ChangedLine(
        file_index=0,
        hunk_index=0,
        patch_line=1,
        kind="addition",
        char_start=0,
        char_end=10,
        old_line=None,
        new_line=1
    )

    mapped = [
        np.array([250, 251, 252, 253, 254, 255])
    ]

    first = measure_coverage(
        [line], mapped, 500, 1
    )

    second = measure_coverage(
        [line], mapped, 500, 2
    )

    assert first["partial_changed_lines"] == 1
    assert first["complete_changed_lines"] == 0

    assert second["partial_changed_lines"] == 1
    assert second["complete_changed_lines"] == 1

    # Unicode line separator inside changed content.
    patch = (
        "diff --git a/a b/a\n"
        "--- a/a\n"
        "+++ b/a\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+a\u2028b\n"
    )

    assert len(parse_changed_lines(patch)) == 2

    print("COVERAGE SELF-TESTS PASSED", flush=True)


def aggregate(rows):

    output = []

    for (mode, budget), group in rows.groupby(
        ["mode", "budget"],
        sort=True
    ):

        subsets = {
            "all": group,

            "byte_truncated":
                group[group["byte_truncated"]],

            "not_byte_truncated":
                group[~group["byte_truncated"]]
        }

        for subset, data in subsets.items():

            record = {
                "mode": mode,
                "budget": int(budget),
                "subset": subset,
                "commits": len(data),
                "repositories": data["repo"].nunique(),

                "total_windows":
                    int(data["actual_windows"].sum()),

                "total_tokens":
                    int(data["total_tokens"].sum()),

                "covered_tokens":
                    int(data["covered_tokens"].sum()),

                "mapped_changed_lines":
                    int(data["mapped_changed_lines"].sum()),

                "partial_changed_lines":
                    int(data["partial_changed_lines"].sum()),

                "complete_changed_lines":
                    int(data["complete_changed_lines"].sum())
            }

            measures = [
                (
                    "token",
                    "token_coverage",
                    "covered_tokens",
                    "total_tokens"
                ),
                (
                    "partial_line",
                    "partial_line_coverage",
                    "partial_changed_lines",
                    "mapped_changed_lines"
                ),
                (
                    "complete_line",
                    "complete_line_coverage",
                    "complete_changed_lines",
                    "mapped_changed_lines"
                ),
                (
                    "hunk",
                    "hunk_coverage",
                    "reached_hunks",
                    "mapped_hunks"
                ),
                (
                    "file",
                    "file_coverage",
                    "reached_files",
                    "mapped_files"
                )
            ]

            for name, column, numerator, denominator in measures:

                record[f"mean_{name}_coverage"] = (
                    float(data[column].mean())
                    if data[column].notna().any()
                    else None
                )

                record[f"pooled_{name}_coverage"] = ratio(
                    int(data[numerator].sum()),
                    int(data[denominator].sum())
                )

            output.append(record)

    return pd.DataFrame(output)


def main():

    started = time.perf_counter()

    print("=" * 65)
    print("E11-C1: CHANGED-LINE COVERAGE")
    print("=" * 65)

    verify_inputs()
    self_test()

    assert not REPORT.exists(), (
        "Existing report directory must be reviewed first."
    )

    val = pd.read_csv(MANIFEST)

    assert len(val) == 323
    assert val["repo"].nunique() == 63

    assert not val.duplicated(
        ["repo", "commit_id"]
    ).any()

    assert val["label"].value_counts().to_dict() == {
        1: 164,
        0: 159
    }

    assert set(val["subset"]) == {"val"} or (
        set(val["subset"]) == {"validation"}
    )

    print("\nVALIDATION ALLOCATION VERIFIED")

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

    full_cap = int(val["patch_bytes"].max())

    print("Maximum patch bytes:", full_cap)

    # Reuse the historical validation loader.
    _, full_patches, full_audit = load_records(
        val,
        EXTRACTION,
        full_cap
    )

    _, capped_patches, capped_audit = load_records(
        val,
        EXTRACTION,
        BYTE_CAP
    )

    assert len(full_patches) == len(val)
    assert len(capped_patches) == len(val)

    rows = []
    parser_failures = []
    structural_rows = []

    for i, record in enumerate(
        val.itertuples(index=False)
    ):

        full_patch = full_patches[i]
        capped_patch = capped_patches[i]

        truncated = (
            int(record.patch_bytes) > BYTE_CAP
        )

        try:

            lines = parse_changed_lines(full_patch)

        except (AssertionError, ValueError) as error:

            parser_failures.append({
                "repo": record.repo,
                "commit_id": record.commit_id,
                "error_type": type(error).__name__
            })

            continue

        structural_rows.append({
            "repo": record.repo,
            "commit_id": record.commit_id,
            "patch_bytes": int(record.patch_bytes),
            "byte_truncated": truncated,
            "changed_lines": len(lines),

            "additions": sum(
                x.kind == "addition" for x in lines
            ),

            "deletions": sum(
                x.kind == "deletion" for x in lines
            ),

            "empty_changed_lines": sum(
                x.char_start == x.char_end
                for x in lines
            )
        })

        full_ids, full_offsets = encode_offsets(
            tokenizer, full_patch
        )

        full_mapped = map_changed_lines(
            lines, full_offsets
        )

        # Both modes use the same full-patch changed-line
        # denominator. The capped representation is mapped
        # back to the full patch's character coordinates.

        if capped_patch == full_patch:

            capped_ids = full_ids
            capped_offsets = full_offsets

        else:

            capped_ids, capped_offsets = encode_offsets(
                tokenizer, capped_patch
            )

        # UTF-8 replacement at a byte-cap boundary can
        # produce a different final character.
        # Restrict mapped offsets to the common prefix.

        common = 0

        for a, b in zip(full_patch, capped_patch):

            if a != b:
                break

            common += 1

        if common < len(capped_patch):

            capped_offsets = capped_offsets.copy()

            invalid = (
                capped_offsets[:, 1] > common
            )

            capped_offsets[invalid] = 0

        capped_mapped = map_changed_lines(
            lines, capped_offsets
        )

        for mode, ids, mapped in [
            ("capped", capped_ids, capped_mapped),
            ("full", full_ids, full_mapped)
        ]:

            previous_partial = 0
            previous_complete = 0

            for budget in BUDGETS:

                result = measure_coverage(
                    lines,
                    mapped,
                    len(ids),
                    budget
                )

                # Use the full-patch mapped denominator
                # for both modes, not just visible lines.

                full_denominator = sum(
                    len(indices) > 0
                    for indices in full_mapped
                )

                if mode == "capped":

                    # A capped line is complete only if
                    # its entire content span is available
                    # and all its capped mapped tokens
                    # are selected.

                    windows = build_windows(
                        len(ids), budget
                    )

                    covered = np.zeros(
                        len(ids), dtype=bool
                    )

                    for start, end in windows:
                        covered[start:end] = True

                    partial = 0
                    complete = 0

                    for line, full_map, cap_map in zip(
                        lines,
                        full_mapped,
                        mapped
                    ):

                        if not len(full_map):
                            continue

                        if not len(cap_map):
                            continue

                        selected = covered[cap_map]

                        partial += int(selected.any())

                        complete += int(
                            line.char_end <= common
                            and selected.all()
                        )

                    result["partial_changed_lines"] = partial
                    result["complete_changed_lines"] = complete

                result["mapped_changed_lines"] = (
                    full_denominator
                )

                result["unmapped_changed_lines"] = (
                    len(lines) - full_denominator
                )

                result["partial_line_coverage"] = ratio(
                    result["partial_changed_lines"],
                    full_denominator
                )

                result["complete_line_coverage"] = ratio(
                    result["complete_changed_lines"],
                    full_denominator
                )

                # Full-patch hunk and file denominators.
                eligible = [
                    j for j, indices in enumerate(full_mapped)
                    if len(indices)
                ]

                windows = build_windows(
                    len(ids), budget
                )

                selected_mask = np.zeros(
                    len(ids), dtype=bool
                )

                for start, end in windows:
                    selected_mask[start:end] = True

                reached = [
                    j for j in eligible
                    if len(mapped[j])
                    and selected_mask[mapped[j]].any()
                ]

                full_hunks = {
                    (lines[j].file_index, lines[j].hunk_index)
                    for j in eligible
                }

                full_files = {
                    lines[j].file_index for j in eligible
                }

                reached_hunks = {
                    (lines[j].file_index, lines[j].hunk_index)
                    for j in reached
                }

                reached_files = {
                    lines[j].file_index for j in reached
                }

                result.update({
                    "mapped_hunks": len(full_hunks),
                    "mapped_files": len(full_files),
                    "reached_hunks": len(reached_hunks),
                    "reached_files": len(reached_files),

                    "hunk_coverage": ratio(
                        len(reached_hunks), len(full_hunks)
                    ),

                    "file_coverage": ratio(
                        len(reached_files), len(full_files)
                    )
                })

                # Addition/deletion metrics are omitted
                # until their common-denominator treatment
                # is independently verified.

                for name in [
                    "mapped_additions",
                    "mapped_deletions",
                    "partial_additions",
                    "partial_deletions",
                    "complete_additions",
                    "complete_deletions"
                ]:

                    result.pop(name)

                assert (
                    result["complete_changed_lines"]
                    <= result["partial_changed_lines"]
                    <= full_denominator
                )

                assert (
                    result["partial_changed_lines"]
                    >= previous_partial
                )

                assert (
                    result["complete_changed_lines"]
                    >= previous_complete
                )

                previous_partial = result[
                    "partial_changed_lines"
                ]

                previous_complete = result[
                    "complete_changed_lines"
                ]

                result.update({
                    "repo": record.repo,
                    "commit_id": record.commit_id,
                    "label": int(record.label),
                    "mode": mode,
                    "patch_bytes": int(record.patch_bytes),
                    "byte_truncated": truncated,
                    "full_patch_tokens": len(full_ids),

                    "full_patch_token_coverage": ratio(
                        result["covered_tokens"],
                        len(full_ids)
                    )
                })

                rows.append(result)

        if (i + 1) % 25 == 0 or i + 1 == len(val):

            print(
                f"Processed {i + 1}/{len(val)} | "
                f"parser failures={len(parser_failures)}",
                flush=True
            )

    # Never silently drop malformed patches.
    if parser_failures:

        print(
            json.dumps(parser_failures, indent=2),
            flush=True
        )

        raise RuntimeError(
            "Parser failures detected. "
            "Review before interpreting coverage."
        )

    results = pd.DataFrame(rows)

    assert len(results) == 323 * 2 * len(BUDGETS)

    assert not results.duplicated([
        "repo", "commit_id", "mode", "budget"
    ]).any()

    structural = pd.DataFrame(structural_rows)

    assert len(structural) == 323

    metrics = aggregate(results)

    assert len(metrics) == 42

    # Verify token and window totals against E11-B2.

    reference = pd.read_csv(
        REACH / "budget_reachability.csv"
    )

    assert "capped_total_windows" in reference.columns
    assert "full_total_windows" in reference.columns

    for budget in BUDGETS:

        expected = reference[
            reference["budget"] == budget
        ].iloc[0]

        for mode in ["capped", "full"]:

            observed = results[
                (results["mode"] == mode)
                & (results["budget"] == budget)
            ]

            assert int(
                observed["actual_windows"].sum()
            ) == int(
                expected[f"{mode}_total_windows"]
            ), (mode, budget)

    print("\nE11-B2 WINDOW WORKLOAD PARITY PASSED")

    REPORT.mkdir(parents=True, exist_ok=False)

    results.to_csv(
        REPORT / "commit_coverage.csv",
        index=False
    )

    structural.to_csv(
        REPORT / "structural_inventory.csv",
        index=False
    )

    metrics.to_csv(
        REPORT / "budget_coverage.csv",
        index=False
    )

    summary = {
        "experiment": "E11-C1",
        "validation_commits": len(val),
        "validation_repositories": val["repo"].nunique(),
        "heldout_test_accessed": False,
        "training_performed": False,
        "model_inference_performed": False,
        "parser_failures": len(parser_failures),
        "window_workload_parity": True,
        "offset_token_id_parity": True,
        "budgets": list(BUDGETS),
        "byte_cap": BYTE_CAP,
        "content_tokens": CONTENT,
        "overlap": OVERLAP,
        "stride": STRIDE,

        "total_changed_lines":
            int(structural["changed_lines"].sum()),

        "empty_changed_lines":
            int(structural["empty_changed_lines"].sum()),

        "coverage_rows": len(results),
        "aggregate_rows": len(metrics),

        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True
        ).strip(),

        "elapsed_seconds":
            time.perf_counter() - started,

        "limitations": [
            "Coverage measures input visibility, not vulnerability localization.",
            "Empty and unmapped content lines are excluded from mapped-token coverage denominators.",
            "Token offsets are tokenizer-provided character spans.",
            "Capped token coverage uses the capped token denominator.",
            "Changed-line, hunk and file coverage use full-patch mapped denominators.",
            "No classification improvement is established by this experiment.",
            "Binary changes and non-hunk metadata are not counted as changed text lines."
        ]
    }

    (REPORT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    print("\nE11-C1 EXECUTION COMPLETE")


if __name__ == "__main__":
    main()
