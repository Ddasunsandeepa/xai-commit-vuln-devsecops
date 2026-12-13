
"""Development-verified structural window inference."""

import numpy as np

from analyze_codejit_e11c1_changed_line_coverage import (
    parse_changed_lines,
    encode_offsets,
    map_changed_lines
)

from analyze_codejit_e11c2_uniform_selection import (
    candidate_windows,
    select_contiguous,
    select_uniform,
    measure_selection
)

from codejit_greedy_window_selection import (
    build_candidate_memberships,
    greedy_order
)

from codejit_random_window_selection import (
    random_order,
    select_random
)

from analyze_codejit_e11b2_fullpatch import (
    infer_sequences
)


BUDGET = 8
MAX_LENGTH = 256
CONTENT_LENGTH = 254
STRIDE = 222

RANDOM_SEEDS = (42, 123, 2026)


def select_windows(
    repo,
    commit_id,
    candidates,
    lines,
    mapped
):

    line_masks, hunk_masks, file_masks = (
        build_candidate_memberships(
            lines,
            mapped,
            candidates
        )
    )

    greedy_result = greedy_order(
        candidates,
        line_masks,
        hunk_masks,
        file_masks,
        max_budget=BUDGET
    )

    # Historical greedy implementation returns
    # the selected order and its trace.
    order, trace = greedy_result

    selections = {
        "contiguous8": select_contiguous(
            candidates, BUDGET
        ),
        "uniform8": select_uniform(
            candidates, BUDGET
        ),
        "greedy8": order[:BUDGET]
    }

    for seed in RANDOM_SEEDS:

        random_indices = random_order(
            repo,
            commit_id,
            candidates,
            seed
        )

        selections[f"random8_seed{seed}"] = (
            select_random(
                random_indices,
                BUDGET
            )
        )

    for name, indices in selections.items():

        assert len(indices) == min(
            BUDGET, len(candidates)
        ), name

        assert len(set(indices)) == len(indices)

        assert all(
            0 <= index < len(candidates)
            for index in indices
        )

    return selections
