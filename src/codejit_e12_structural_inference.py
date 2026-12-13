
"""Full-patch structural inference using frozen E11 components."""

import numpy as np
import pandas as pd

from scipy.special import expit

from codejit_e12_window_runner import (
    parse_changed_lines,
    encode_offsets,
    map_changed_lines,
    candidate_windows,
    select_windows,
    measure_selection,
    infer_sequences
)

from analyze_codejit_e11d3_reliability import features


def prepare_patch(
    repo,
    commit_id,
    patch,
    tokenizer
):

    ids, offsets = encode_offsets(
        tokenizer,
        patch
    )

    lines = parse_changed_lines(patch)

    mapped = map_changed_lines(
        lines,
        offsets
    )

    candidates = candidate_windows(
        len(ids)
    )

    selections = select_windows(
        repo,
        commit_id,
        candidates,
        lines,
        mapped
    )

    sequences = []
    sequence_index = {}
    selection_index = {}
    coverage = {}

    for method, selected in selections.items():

        selection_index[method] = []

        for index in selected:

            start, end = candidates[index]

            sequence = tuple(
                [tokenizer.bos_token_id]
                + ids[start:end]
                + [tokenizer.eos_token_id]
            )

            assert 2 <= len(sequence) <= 256

            if sequence not in sequence_index:

                sequence_index[sequence] = len(
                    sequences
                )

                sequences.append(sequence)

            selection_index[method].append(
                sequence_index[sequence]
            )

        coverage[method] = measure_selection(
            lines,
            mapped,
            len(ids),
            candidates,
            selected
        )

    return {
        "sequences": sequences,
        "selection_index": selection_index,
        "selected_candidates": selections,
        "coverage": coverage,
        "candidate_windows": len(candidates)
    }


def aggregate_patch(
    prepared,
    scores
):

    scores = np.asarray(scores, dtype=float)

    assert len(scores) == len(
        prepared["sequences"]
    )

    assert np.isfinite(scores).all()

    assert ((scores >= 0) &
            (scores <= 1)).all()

    results = {}

    for method, indices in (
        prepared["selection_index"].items()
    ):

        results[method] = {
            "score": float(
                scores[indices].max()
            ),
            "candidate_windows": (
                prepared["candidate_windows"]
            ),
            **prepared["coverage"][method]
        }

    return results


def calibrate_greedy(
    raw_score,
    actual_windows,
    parameters
):

    frame = pd.DataFrame({
        "score": [raw_score],
        "windows_greedy": [actual_windows]
    })

    X = features(
        frame,
        "window_aware"
    )

    mean = np.asarray(
        parameters["scaler_mean"]
    )

    scale = np.asarray(
        parameters["scaler_scale"]
    )

    coefficients = np.asarray(
        parameters["coefficients"]
    )

    intercept = np.asarray(
        parameters["intercept"]
    )

    assert np.all(scale > 0)

    standardized = (X - mean) / scale

    probability = expit(
        standardized @ coefficients.T
        + intercept
    )

    return float(
        probability.reshape(-1)[0]
    )
