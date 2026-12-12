from pathlib import Path
import hashlib
import json
import time
import subprocess

import numpy as np
import pandas as pd
import torch
import transformers

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from analyze_codejit_e11c1_changed_line_coverage import (
    ROOT,
    MODEL,
    MANIFEST,
    EXTRACTION,
    load_records,
    encode_offsets
)

from analyze_codejit_e11c2_uniform_selection import (
    candidate_windows
)

from analyze_codejit_e11b2_fullpatch import (
    infer_sequences,
    aggregate,
    calculate_metrics,
    BATCH_SIZE,
    THRESHOLD
)


OUT = ROOT / "reports/codejit_e11c4_selection_inference"

C2 = ROOT / "reports/codejit_e11c2_uniform_selection"
C3 = ROOT / "reports/codejit_e11c3_greedy_selection"
B2 = ROOT / "reports/codejit_e11b2_fullpatch"

PROTOCOL_PATH = ROOT / "reports/codejit_e11c4_protocol.json"

KEYS = ["repo", "commit_id"]
GROUP_KEYS = KEYS + ["method", "budget"]

LOCATION_KEYS = KEYS + ["candidate_index"]

INPUT_KEYS = KEYS + ["input_ids_sha256"]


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
        np.asarray(ids, dtype="<i8").tobytes()
    ).hexdigest()


def verify_fingerprints(fingerprints):

    for relative, expected in fingerprints.items():

        path = ROOT / relative

        assert path.is_file(), path
        assert sha256_file(path) == expected, path


def compare_scores(current, reference, keys, tolerance):

    joined = current.merge(
        reference,
        on=keys,
        suffixes=("_current", "_reference"),
        validate="one_to_one"
    )

    assert len(joined) == len(current) == len(reference)

    differences = np.abs(
        joined["score_current"]
        - joined["score_reference"]
    )

    disagreements = int(
        (
            (joined["score_current"] >= THRESHOLD)
            !=
            (joined["score_reference"] >= THRESHOLD)
        ).sum()
    )

    joined["absolute_difference"] = differences

    summary = {
        "rows": len(joined),
        "max_absolute_difference": float(differences.max()),
        "mean_absolute_difference": float(differences.mean()),
        "classification_disagreements": disagreements,
        "tolerance": tolerance,
        "passed": bool(
            differences.max() <= tolerance
            and disagreements == 0
        )
    }

    return joined, summary


def main():

    started = time.perf_counter()

    outputs = [
        "unique_window_predictions.csv",
        "candidate_window_predictions.csv",
        "commit_predictions.csv",
        "budget_metrics.csv",
        "reference_window_parity.csv",
        "reference_commit_parity.csv",
        "random_seed_summary.csv",
        "summary.json"
    ]

    for name in outputs:
        assert not (OUT / name).exists(), name

    protocol = json.loads(PROTOCOL_PATH.read_text())

    lock = json.loads(
        (OUT / "pre_inference_lock.json").read_text()
    )

    prep = json.loads(
        (OUT / "selection_preparation_summary.json").read_text()
    )

    verify_fingerprints(protocol["input_fingerprints"])
    verify_fingerprints(lock["fingerprints"])

    assert prep["protocol_sha256"] == sha256_file(PROTOCOL_PATH)

    assert protocol["heldout_test_accessed"] is False
    assert prep["heldout_test_accessed"] is False
    assert prep["model_inference_performed"] is False

    assert BATCH_SIZE == protocol["batch_size"] == 4
    assert THRESHOLD == protocol["threshold"] == 0.5

    tolerance = protocol["reference_score_tolerance"]

    assert tolerance == 0.0001

    assert torch.__version__ == "2.11.0+cu128"
    assert transformers.__version__ == "5.16.1"
    assert torch.version.cuda == "12.8"

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    torch.set_float32_matmul_precision("highest")

    print("PASS | Frozen artifacts and runtime")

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

    selections = pd.concat(
        [
            pd.read_csv(C2 / "window_selections.csv"),
            pd.read_csv(C3 / "window_selections.csv"),
            pd.read_csv(OUT / "random_window_selections.csv")
        ],
        ignore_index=True
    )

    coverage = pd.concat(
        [
            pd.read_csv(C2 / "commit_coverage.csv"),
            pd.read_csv(C3 / "commit_coverage.csv"),
            pd.read_csv(OUT / "random_commit_coverage.csv")
        ],
        ignore_index=True
    )

    assert len(selections) == 107532
    assert len(coverage) == 13566

    assert not selections.duplicated(
        GROUP_KEYS + ["selection_rank"]
    ).any()

    assert not coverage.duplicated(GROUP_KEYS).any()

    assert set(selections["method"]) == set(protocol["methods"])

    locations = selections.drop_duplicates(
        LOCATION_KEYS
    ).copy()

    assert len(locations) == 11696

    assert (
        selections.groupby(LOCATION_KEYS)["input_ids_sha256"]
        .nunique() == 1
    ).all()

    unique = locations.drop_duplicates(INPUT_KEYS)

    assert len(unique) == 11690

    valid_keys = set(
        val[KEYS].itertuples(index=False, name=None)
    )

    assert set(
        locations[KEYS].itertuples(index=False, name=None)
    ) == valid_keys

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        local_files_only=True
    )

    assert tokenizer.is_fast
    assert tokenizer.bos_token_id == 0
    assert tokenizer.eos_token_id == 2
    assert tokenizer.pad_token_id == 1
    assert tokenizer.padding_side == "right"

    _, patches, _ = load_records(
        val,
        EXTRACTION,
        int(val["patch_bytes"].max())
    )

    assert len(patches) == 323

    location_groups = {
        key: group.sort_values("candidate_index")
        for key, group in locations.groupby(KEYS, sort=False)
    }

    sequence_cache = {}
    location_records = []

    for record, patch in zip(
        val.itertuples(index=False),
        patches
    ):

        key = (record.repo, record.commit_id)

        ids, _ = encode_offsets(tokenizer, patch)

        candidates = candidate_windows(len(ids))

        for row in location_groups[key].itertuples(index=False):

            index = int(row.candidate_index)

            assert 0 <= index < len(candidates)

            start, end = candidates[index]

            sequence = tuple(
                [0] + list(ids[start:end]) + [2]
            )

            digest = input_hash(sequence)

            assert digest == row.input_ids_sha256
            assert start == row.token_start
            assert end == row.token_end
            assert len(sequence) == row.model_token_count
            assert len(sequence) <= 256

            cache_key = (*key, digest)

            if cache_key in sequence_cache:
                assert sequence_cache[cache_key] == sequence
            else:
                sequence_cache[cache_key] = sequence

            location_records.append({
                "repo": record.repo,
                "commit_id": record.commit_id,
                "label": int(record.label),
                "candidate_index": index,
                "token_start": start,
                "token_end": end,
                "model_token_count": len(sequence),
                "input_ids_sha256": digest
            })

    assert len(sequence_cache) == 11690

    location_frame = pd.DataFrame(location_records)

    assert len(location_frame) == 11696

    print("PASS | All model input fingerprints reconstructed")

    # Historical full-patch reference.
    reference = pd.read_csv(
        B2 / "window_predictions.csv"
    )

    reference = reference[
        reference["mode"] == "full"
    ].copy()

    reference = reference.rename(columns={
        "window_index": "candidate_index",
        "start_token": "token_start",
        "end_token": "token_end",
        "model_input_tokens": "model_token_count"
    })

    assert len(reference) == 6439

    assert not reference.duplicated(LOCATION_KEYS).any()

    contiguous = selections[
        (selections["method"] == "contiguous")
        & (selections["budget"] == 64)
    ]

    assert len(contiguous) == 6439

    assert set(
        contiguous[LOCATION_KEYS].itertuples(
            index=False, name=None
        )
    ) == set(
        reference[LOCATION_KEYS].itertuples(
            index=False, name=None
        )
    )

    replay = reference.merge(
        location_frame,
        on=LOCATION_KEYS,
        suffixes=("_historical", "_current"),
        validate="one_to_one",
        sort=False
    )

    assert len(replay) == 6439

    for column in [
        "label",
        "token_start",
        "token_end",
        "model_token_count"
    ]:

        assert (
            replay[f"{column}_historical"]
            == replay[f"{column}_current"]
        ).all()

    print("PASS | Historical reference locations")

    model, loading_info = (
        AutoModelForSequenceClassification.from_pretrained(
            MODEL,
            local_files_only=True,
            use_safetensors=True,
            output_loading_info=True
        )
    )

    for field in [
        "missing_keys",
        "unexpected_keys",
        "mismatched_keys",
        "error_msgs"
    ]:

        assert not loading_info.get(field), loading_info

    assert model.config.num_labels == 2

    model = model.float().to(device).eval()

    torch.cuda.reset_peak_memory_stats(device)

    # Replay the historical prefix windows separately,
    # preserving the frozen validation order.

    first_windows = location_frame[
        location_frame["candidate_index"] == 0
    ].copy()

    first_windows = val[KEYS].merge(
        first_windows,
        on=KEYS,
        validate="one_to_one",
        sort=False
    )

    first_keys = list(
        first_windows[INPUT_KEYS].itertuples(
            index=False, name=None
        )
    )

    assert len(first_keys) == 323

    first_scores, prefix_seconds = infer_sequences(
        model,
        tokenizer,
        [sequence_cache[key] for key in first_keys],
        device
    )

    score_cache = dict(zip(first_keys, first_scores))

    # Replay remaining unique historical contiguous inputs.

    replay_keys = list(
        replay[INPUT_KEYS].itertuples(
            index=False, name=None
        )
    )

    historical_remaining = list(dict.fromkeys(
        key for key in replay_keys
        if key not in score_cache
    ))

    replay_scores, replay_seconds = infer_sequences(
        model,
        tokenizer,
        [
            sequence_cache[key]
            for key in historical_remaining
        ],
        device
    )

    score_cache.update(
        zip(historical_remaining, replay_scores)
    )

    replay_current = replay[LOCATION_KEYS].copy()

    replay_current["score"] = [
        score_cache[key] for key in replay_keys
    ]

    parity, parity_summary = compare_scores(
        replay_current,
        reference[LOCATION_KEYS + ["score"]],
        LOCATION_KEYS,
        tolerance
    )

    print("\nWINDOW REFERENCE PARITY:")

    print(json.dumps(parity_summary, indent=2))

    if not parity_summary["passed"]:

        failure = OUT / "failed_reference_window_parity.csv"

        parity.to_csv(failure, index=False)

        raise RuntimeError(
            "Historical window replay failed. "
            "New selection inference was not executed."
        )

    print("PASS | Historical window score replay")

    # Only after the historical replay gate passes:
    # score the remaining unique selection inputs.

    remaining = [
        key for key in sequence_cache
        if key not in score_cache
    ]

    print("New unique inputs:", len(remaining))

    if remaining:

        new_scores, new_seconds = infer_sequences(
            model,
            tokenizer,
            [sequence_cache[key] for key in remaining],
            device
        )

        score_cache.update(zip(remaining, new_scores))

    else:
        new_seconds = 0.0

    assert len(score_cache) == 11690

    assert all(
        np.isfinite(score)
        and 0 <= score <= 1
        for score in score_cache.values()
    )

    unique_scores = pd.DataFrame([
        {
            "repo": key[0],
            "commit_id": key[1],
            "input_ids_sha256": key[2],
            "score": score
        }
        for key, score in score_cache.items()
    ])

    candidate_scores = location_frame.merge(
        unique_scores,
        on=INPUT_KEYS,
        validate="many_to_one"
    )

    assert len(candidate_scores) == 11696

    scored = selections.merge(
        unique_scores,
        on=INPUT_KEYS,
        validate="many_to_one"
    )

    assert len(scored) == 107532
    assert scored["score"].notna().all()

    coverage_index = coverage.set_index(GROUP_KEYS)

    predictions = []

    for key, group in scored.groupby(
        GROUP_KEYS,
        sort=False
    ):

        record = coverage_index.loc[key]

        group = group.sort_values("selection_rank")

        values = group["score"].to_numpy(dtype=float)

        assert len(values) == record["actual_windows"]

        assert group["candidate_index"].tolist() == json.loads(
            record["selected_indices"]
        )

        for method in protocol["aggregations"]:

            score = float(aggregate(values, method))

            predictions.append({
                "repo": key[0],
                "commit_id": key[1],
                "method": key[2],
                "budget": key[3],
                "aggregation": method,
                "label": int(record["label"]),
                "patch_bytes": int(record["patch_bytes"]),
                "byte_truncated": bool(record["byte_truncated"]),
                "windows": len(values),
                "candidate_windows": int(
                    record["candidate_windows"]
                ),
                "selected_input_tokens": int(
                    group["model_token_count"].sum()
                ),
                "partial_line_coverage": float(
                    record["partial_line_coverage"]
                ),
                "complete_line_coverage": float(
                    record["complete_line_coverage"]
                ),
                "score": score,
                "prediction": int(score >= THRESHOLD)
            })

    pred = pd.DataFrame(predictions)

    assert len(pred) == 40698

    assert not pred.duplicated(
        GROUP_KEYS + ["aggregation"]
    ).any()

    # Verify label alignment against the frozen manifest.

    label_check = pred.merge(
        val[KEYS + ["label"]],
        on=KEYS,
        suffixes=("_current", "_manifest"),
        validate="many_to_one"
    )

    assert len(label_check) == len(pred)

    assert (
        label_check["label_current"]
        == label_check["label_manifest"]
    ).all()

    # Historical commit-level parity for all
    # contiguous budgets and aggregation strategies.

    commit_reference = pd.read_csv(
        B2 / "commit_predictions.csv"
    )

    commit_reference = commit_reference[
        commit_reference["mode"] == "full"
    ]

    commit_keys = KEYS + ["budget", "aggregation"]

    current_contiguous = pred[
        pred["method"] == "contiguous"
    ]

    assert len(current_contiguous) == 6783

    commit_parity, commit_parity_summary = compare_scores(
        current_contiguous[commit_keys + ["score"]],
        commit_reference[commit_keys + ["score"]],
        commit_keys,
        tolerance
    )

    print("\nCOMMIT REFERENCE PARITY:")

    print(json.dumps(commit_parity_summary, indent=2))

    if not commit_parity_summary["passed"]:

        commit_parity.to_csv(
            OUT / "failed_reference_commit_parity.csv",
            index=False
        )

        raise RuntimeError(
            "Historical commit-level replay failed."
        )

    # Budget-one and exhausted-candidate equivalence.

    first = pred[pred["budget"] == 1]

    assert (
        first.groupby(KEYS + ["aggregation"])["score"]
        .agg(lambda x: x.max() - x.min())
        <= 1e-12
    ).all()

    exhausted = pred[
        pred["budget"] >= pred["candidate_windows"]
    ]

    assert (
        exhausted.groupby(
            KEYS + ["budget", "aggregation"]
        )["score"].agg(lambda x: x.max() - x.min())
        <= 1e-12
    ).all()

    print("PASS | Budget-one prediction equivalence")
    print("PASS | Exhausted candidate prediction equivalence")

    metrics = []

    for key, group in pred.groupby(
        ["method", "budget", "aggregation"]
    ):

        assert len(group) == 323

        subsets = {
            "all": group,
            "byte_truncated":
                group[group["byte_truncated"]],
            "not_byte_truncated":
                group[~group["byte_truncated"]]
        }

        for subset, frame in subsets.items():

            result = calculate_metrics(
                frame["label"],
                frame["score"]
            )

            result.update({
                "method": key[0],
                "budget": key[1],
                "aggregation": key[2],
                "subset": subset
            })

            metrics.append(result)

    metrics = pd.DataFrame(metrics)

    assert len(metrics) == 378

    random_metrics = metrics[
        metrics["method"].str.startswith("random_")
    ]

    random_summary = random_metrics.groupby(
        ["budget", "aggregation", "subset"]
    )[
        [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "mcc",
            "roc_auc",
            "average_precision"
        ]
    ].agg(["mean", "std", "min", "max"])

    random_summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in random_summary.columns
    ]

    random_summary = random_summary.reset_index()

    assert len(random_summary) == 63

    primary = metrics[
        (metrics["budget"] == 8)
        & (metrics["aggregation"] == "max")
        & (metrics["subset"] == "all")
    ].set_index("method")

    summary = {
        "experiment": "E11-C4-selection-inference",
        "validation_commits": 323,
        "validation_repositories": 63,
        "heldout_test_accessed": False,
        "training_performed": False,
        "model_inference_performed": True,
        "logical_window_selections": len(selections),
        "unique_model_inputs": len(unique_scores),
        "unique_candidate_locations": len(candidate_scores),
        "historical_unique_inputs": (
            len(first_keys) + len(historical_remaining)
        ),
        "new_unique_inputs": len(remaining),
        "commit_prediction_rows": len(pred),
        "metric_rows": len(metrics),
        "window_reference_parity": parity_summary,
        "commit_reference_parity": commit_parity_summary,
        "budget_one_prediction_parity": True,
        "exhausted_candidate_prediction_parity": True,
        "primary_comparison": {
            "budget": 8,
            "aggregation": "max",
            "greedy_f1": float(primary.loc["greedy", "f1"]),
            "contiguous_f1": float(
                primary.loc["contiguous", "f1"]
            ),
            "delta_f1": float(
                primary.loc["greedy", "f1"]
                - primary.loc["contiguous", "f1"]
            )
        },
        "runtime": {
            "prefix_inference_seconds": prefix_seconds,
            "historical_remaining_seconds": replay_seconds,
            "new_input_inference_seconds": new_seconds,
            "peak_cuda_memory_mib": (
                torch.cuda.max_memory_allocated(device)
                / 1024**2
            ),
            "total_seconds": time.perf_counter() - started
        },
        "environment": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "batch_size": BATCH_SIZE,
            "precision": "float32"
        },
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "pre_inference_lock_sha256": sha256_file(
            OUT / "pre_inference_lock.json"
        ),
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True
        ).strip(),
        "limitations": protocol["limitations"]
    }

    frames = {
        "unique_window_predictions.csv": unique_scores,
        "candidate_window_predictions.csv": candidate_scores,
        "commit_predictions.csv": pred,
        "budget_metrics.csv": metrics,
        "reference_window_parity.csv": parity,
        "reference_commit_parity.csv": commit_parity,
        "random_seed_summary.csv": random_summary
    }

    for name, frame in frames.items():

        frame.to_csv(OUT / name, index=False)

    summary["output_fingerprints"] = {
        name: sha256_file(OUT / name)
        for name in frames
    }

    with (OUT / "summary.json").open(
        "x", encoding="utf-8"
    ) as handle:

        json.dump(summary, handle, indent=2)

    print("\n" + json.dumps(summary, indent=2))

    print("\nE11-C4 INFERENCE AND EVALUATION PASSED")


if __name__ == "__main__":
    main()
