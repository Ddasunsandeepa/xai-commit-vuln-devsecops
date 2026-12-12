from pathlib import Path
import hashlib
import json
import time
import subprocess

import numpy as np
import pandas as pd

from transformers import AutoTokenizer

from analyze_codejit_e11c1_changed_line_coverage import (
    ROOT,
    MODEL,
    MANIFEST,
    EXTRACTION,
    BYTE_CAP,
    parse_changed_lines,
    encode_offsets,
    map_changed_lines,
    load_records
)

from analyze_codejit_e11c2_uniform_selection import (
    candidate_windows,
    select_contiguous,
    select_uniform,
    measure_selection
)

from codejit_random_window_selection import (
    random_order,
    select_random
)


PROTOCOL_PATH = (
    ROOT / "reports/codejit_e11c4_protocol.json"
)

OUT = (
    ROOT / "reports/codejit_e11c4_selection_inference"
)

C2 = (
    ROOT / "reports/codejit_e11c2_uniform_selection"
)

C3 = (
    ROOT / "reports/codejit_e11c3_greedy_selection"
)

KEYS = ["repo", "commit_id"]

GROUP_KEYS = KEYS + ["method", "budget"]


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def input_hash(ids):

    return hashlib.sha256(
        np.asarray(
            ids,
            dtype="<i8"
        ).tobytes()
    ).hexdigest()


def main():

    started = time.perf_counter()

    assert not OUT.exists()

    protocol = json.loads(
        PROTOCOL_PATH.read_text()
    )

    budgets = protocol["budgets"]
    methods = protocol["methods"]
    seeds = protocol["random_seeds"]

    assert protocol["heldout_test_accessed"] is False

    for relative, expected in (
        protocol["input_fingerprints"].items()
    ):

        path = ROOT / relative

        assert path.is_file(), path

        assert sha256_file(path) == expected, path

    print("PASS | Frozen input fingerprints")

    val = pd.read_csv(MANIFEST)

    assert len(val) == 323
    assert val["repo"].nunique() == 63

    assert val["label"].value_counts().to_dict() == {
        1: 164,
        0: 159
    }

    assert not val.duplicated(KEYS).any()

    assert set(
        val["subset"].str.lower()
    ).issubset({"val", "validation"})

    existing = pd.concat(
        [
            pd.read_csv(
                C2 / "window_selections.csv"
            ),
            pd.read_csv(
                C3 / "window_selections.csv"
            )
        ],
        ignore_index=True
    )

    coverage = pd.concat(
        [
            pd.read_csv(
                C2 / "commit_coverage.csv"
            ),
            pd.read_csv(
                C3 / "commit_coverage.csv"
            )
        ],
        ignore_index=True
    )

    assert len(existing) == 53766
    assert len(coverage) == 6783

    assert not existing.duplicated(
        GROUP_KEYS + ["selection_rank"]
    ).any()

    assert not coverage.duplicated(
        GROUP_KEYS
    ).any()

    valid_keys = set(
        val[KEYS].itertuples(
            index=False,
            name=None
        )
    )

    assert set(
        existing[KEYS].itertuples(
            index=False,
            name=None
        )
    ) == valid_keys

    assert set(
        coverage[KEYS].itertuples(
            index=False,
            name=None
        )
    ) == valid_keys

    existing_groups = {
        key: group.sort_values("selection_rank")
        for key, group in existing.groupby(
            GROUP_KEYS,
            sort=False
        )
    }

    coverage_groups = coverage.set_index(
        GROUP_KEYS
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        local_files_only=True
    )

    assert tokenizer.is_fast
    assert tokenizer.bos_token_id == 0
    assert tokenizer.eos_token_id == 2
    assert tokenizer.pad_token_id == 1

    # Load only the frozen validation patches.
    full_limit = int(val["patch_bytes"].max())

    _, patches, _ = load_records(
        val,
        EXTRACTION,
        full_limit
    )

    assert len(patches) == len(val)

    random_rows = []
    random_coverage = []
    verified_rows = 0

    for position, (record, patch) in enumerate(
        zip(
            val.itertuples(index=False),
            patches
        )
    ):

        repo = record.repo
        commit_id = record.commit_id

        ids, offsets = encode_offsets(
            tokenizer,
            patch
        )

        candidates = candidate_windows(len(ids))

        lines = parse_changed_lines(patch)

        mapped = map_changed_lines(
            lines,
            offsets
        )

        # Verify all previously recorded selections.
        hash_cache = {}

        def window_metadata(index):

            start, end = candidates[index]

            if index not in hash_cache:

                sequence = (
                    [0] + list(ids[start:end]) + [2]
                )

                hash_cache[index] = (
                    start,
                    end,
                    len(sequence),
                    input_hash(sequence)
                )

            return hash_cache[index]

        for budget in budgets:

            for method in [
                "contiguous",
                "uniform",
                "greedy"
            ]:

                key = (
                    repo,
                    commit_id,
                    method,
                    budget
                )

                group = existing_groups[key]

                selected = (
                    group["candidate_index"]
                    .astype(int)
                    .tolist()
                )

                count = min(
                    budget,
                    len(candidates)
                )

                assert len(selected) == count
                assert len(set(selected)) == count
                assert selected[0] == 0

                assert group[
                    "selection_rank"
                ].tolist() == list(range(count))

                reference = coverage_groups.loc[key]

                assert int(reference["label"]) == int(
                    record.label
                )

                assert int(
                    reference["total_tokens"]
                ) == len(ids)

                assert int(
                    reference["candidate_windows"]
                ) == len(candidates)

                assert json.loads(
                    reference["selected_indices"]
                ) == selected

                if method == "contiguous":

                    assert selected == select_contiguous(
                        candidates,
                        budget
                    )

                elif method == "uniform":

                    assert selected == select_uniform(
                        candidates,
                        budget
                    )

                for row in group.itertuples(index=False):

                    index = int(row.candidate_index)

                    assert 0 <= index < len(candidates)

                    start, end, length, digest = (
                        window_metadata(index)
                    )

                    assert start == row.token_start
                    assert end == row.token_end
                    assert length == row.model_token_count

                    assert digest == row.input_ids_sha256

                    verified_rows += 1

        # Generate random selections without using labels
        # or model scores.

        for seed in seeds:

            method = f"random_{seed}"

            order = random_order(
                repo,
                commit_id,
                candidates,
                seed
            )

            for budget in budgets:

                selected = select_random(
                    order,
                    budget
                )

                result = measure_selection(
                    lines,
                    mapped,
                    len(ids),
                    candidates,
                    selected
                )

                result.update({
                    "repo": repo,
                    "commit_id": commit_id,
                    "label": int(record.label),
                    "patch_bytes": int(record.patch_bytes),
                    "byte_truncated": (
                        int(record.patch_bytes) > BYTE_CAP
                    ),
                    "method": method,
                    "budget": budget,
                    "candidate_windows": len(candidates),
                    "selected_indices": json.dumps(selected)
                })

                random_coverage.append(result)

                for rank, index in enumerate(selected):

                    start, end, length, digest = (
                        window_metadata(index)
                    )

                    random_rows.append({
                        "repo": repo,
                        "commit_id": commit_id,
                        "method": method,
                        "budget": budget,
                        "selection_rank": rank,
                        "candidate_index": index,
                        "token_start": start,
                        "token_end": end,
                        "model_token_count": length,
                        "input_ids_sha256": digest
                    })

        if (
            (position + 1) % 25 == 0
            or position + 1 == len(val)
        ):

            print(
                f"Prepared {position + 1}/{len(val)} commits",
                flush=True
            )

    assert verified_rows == 53766

    random_frame = pd.DataFrame(random_rows)

    random_cov = pd.DataFrame(random_coverage)

    assert len(random_frame) == 53766
    assert len(random_cov) == 6783

    combined = pd.concat(
        [existing, random_frame],
        ignore_index=True
    )

    combined_cov = pd.concat(
        [coverage, random_cov],
        ignore_index=True
    )

    assert len(combined) == 107532
    assert len(combined_cov) == 13566

    assert set(combined["method"]) == set(methods)

    assert not combined.duplicated(
        GROUP_KEYS + ["selection_rank"]
    ).any()

    assert not combined_cov.duplicated(
        GROUP_KEYS
    ).any()

    counts = combined.groupby(
        GROUP_KEYS
    ).size().rename("observed_windows")

    checked = combined_cov.merge(
        counts.reset_index(),
        on=GROUP_KEYS,
        validate="one_to_one"
    )

    assert len(checked) == 13566

    assert (
        checked["observed_windows"]
        == checked["actual_windows"]
    ).all()

    assert (
        checked["actual_windows"]
        == np.minimum(
            checked["budget"],
            checked["candidate_windows"]
        )
    ).all()

    # Identical candidate locations must have identical
    # model input fingerprints across every method.

    shared = combined.groupby(
        KEYS + ["candidate_index"]
    )["input_ids_sha256"].nunique()

    assert (shared == 1).all()

    first = combined[
        combined["budget"] == 1
    ]

    assert len(first) == 323 * 6
    assert (first["candidate_index"] == 0).all()

    assert (
        first.groupby(KEYS)["input_ids_sha256"]
        .nunique() == 1
    ).all()

    # When all candidates fit, every strategy must
    # select exactly the same candidate set.

    exhausted = checked[
        checked["budget"] >= checked["candidate_windows"]
    ]

    for row in exhausted.itertuples(index=False):

        selected = json.loads(row.selected_indices)

        assert set(selected) == set(
            range(row.candidate_windows)
        )

    unique_locations = combined.drop_duplicates(
        KEYS + ["candidate_index"]
    )

    unique_inputs = combined.drop_duplicates(
        KEYS + ["input_ids_sha256"]
    )

    # Create outputs only after all verification gates pass.

    OUT.mkdir(exist_ok=False)

    random_frame.to_csv(
        OUT / "random_window_selections.csv",
        index=False
    )

    random_cov.to_csv(
        OUT / "random_commit_coverage.csv",
        index=False
    )

    summary = {
        "experiment": "E11-C4-selection-preparation",
        "validation_commits": len(val),
        "validation_repositories": val["repo"].nunique(),
        "heldout_test_accessed": False,
        "training_performed": False,
        "model_inference_performed": False,
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "verified_existing_window_rows": verified_rows,
        "random_window_rows": len(random_frame),
        "random_coverage_rows": len(random_cov),
        "combined_logical_window_rows": len(combined),
        "combined_coverage_rows": len(combined_cov),
        "unique_candidate_locations": len(unique_locations),
        "unique_commit_model_inputs": len(unique_inputs),
        "matched_window_counts": True,
        "shared_window_hash_parity": True,
        "budget_one_parity": True,
        "exhausted_candidate_parity": True,
        "random_seeds": seeds,
        "elapsed_seconds": time.perf_counter() - started,
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True
        ).strip()
    }

    (OUT / "selection_preparation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    print("\n" + json.dumps(summary, indent=2))

    print("\nE11-C4 SELECTION PREPARATION PASSED")


if __name__ == "__main__":
    main()
