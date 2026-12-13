
"""Unified CodeJIT evaluation inference.

No fitting, threshold optimization or dataset extraction.
"""

import gc
import json

import joblib
import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from codejit_e12_baselines import predict_baseline

from codejit_e12_transformer_replay import (
    replay_checkpoint,
    sha256
)

from codejit_e12_structural_inference import (
    prepare_patch,
    aggregate_patch,
    calibrate_greedy
)

from analyze_codejit_e11b2_fullpatch import (
    infer_sequences
)


TRANSFORMERS = (
    "codebert_message",
    "codebert_code",
    "codebert_combined",
    "graphcodebert_message",
    "graphcodebert_code",
    "graphcodebert_combined"
)

STRUCTURAL_METHODS = (
    "contiguous8",
    "uniform8",
    "greedy8",
    "random8_seed42",
    "random8_seed123",
    "random8_seed2026"
)

CANDIDATES = (
    "always_positive",
    "tfidf_lr_message",
    "tfidf_lr_code",
    "tfidf_lr_combined",
    *TRANSFORMERS,
    *STRUCTURAL_METHODS,
    "greedy8_window_aware"
)


def validate_records(records):

    required = {
        "repo", "commit_id", "label",
        "message", "code", "full_patch"
    }

    if not required.issubset(records.columns):
        raise ValueError("Missing record columns")

    if records.empty:
        raise ValueError("Empty evaluation cohort")

    if records.duplicated(
        ["repo", "commit_id"]
    ).any():
        raise ValueError("Duplicate commit identities")

    if not records["label"].isin([0, 1]).all():
        raise ValueError("Invalid labels")

    for column in ["message", "code", "full_patch"]:

        if not records[column].map(
            lambda value: isinstance(value, str)
        ).all():
            raise ValueError(f"Invalid {column}")

    return records.sort_values(
        ["repo", "commit_id"]
    ).reset_index(drop=True)


def run_candidates(
    records,
    checkpoints,
    baseline_models,
    calibrator,
    device="cuda:0"
):

    records = validate_records(records)

    keys = records[
        ["repo", "commit_id", "label"]
    ].copy()

    outputs = []

    def append_scores(candidate, scores):

        scores = np.asarray(
            scores,
            dtype=np.float64
        )

        if scores.shape != (len(records),):
            raise ValueError("Prediction count mismatch")

        if not np.isfinite(scores).all():
            raise ValueError("Non-finite probabilities")

        if not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("Invalid probabilities")

        frame = keys.copy()

        frame["candidate"] = candidate
        frame["score"] = scores

        outputs.append(frame)

    # Reference baseline.

    append_scores(
        "always_positive",
        np.ones(len(records))
    )

    # Frozen conventional models.

    for mode in ("message", "code", "combined"):

        candidate = f"tfidf_lr_{mode}"

        item = baseline_models[candidate]

        if sha256(item["path"]) != item["sha256"]:
            raise ValueError("Baseline hash mismatch")

        model = joblib.load(item["path"])

        scores = predict_baseline(
            model,
            records["message"].tolist(),
            records["code"].tolist(),
            mode
        )

        append_scores(candidate, scores)

        print("Completed:", candidate, flush=True)

        del model

    # Original transformer checkpoints.

    for candidate in TRANSFORMERS:

        item = checkpoints[candidate]

        mode = candidate.split("_", 1)[1]

        result = replay_checkpoint(
            checkpoint=item["path"],
            records=records,
            mode=mode,
            max_length=256,
            message_budget=64,
            batch_size=4,
            expected_model_hash=item["model_sha256"],
            expected_tokenizer_hash=item["tokenizer_sha256"],
            device=device,
            precision="fp16"
        )

        pd.testing.assert_frame_equal(
            result[["repo", "commit_id", "label"]],
            keys,
            check_dtype=False
        )

        append_scores(
            candidate,
            result["score"].to_numpy()
        )

        print("Completed:", candidate, flush=True)

    # Full-patch structural inference.

    item = checkpoints["graphcodebert_code"]

    checkpoint = item["path"]

    torch.set_float32_matmul_precision("highest")

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint,
        local_files_only=True,
        trust_remote_code=False
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            checkpoint,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True
        )
        .float()
        .to(device)
        .eval()
    )

    structural_scores = {
        method: []
        for method in STRUCTURAL_METHODS
    }

    calibrated_scores = []
    structural_audit = []

    try:

        for number, row in enumerate(
            records.itertuples(index=False),
            start=1
        ):

            prepared = prepare_patch(
                row.repo,
                row.commit_id,
                row.full_patch,
                tokenizer
            )

            with torch.no_grad():

                with torch.autocast(
                    device_type="cuda",
                    enabled=False
                ):

                    scores, elapsed = infer_sequences(
                        model,
                        tokenizer,
                        prepared["sequences"],
                        torch.device(device)
                    )

            results = aggregate_patch(
                prepared,
                scores
            )

            if set(results) != set(STRUCTURAL_METHODS):
                raise ValueError("Unexpected methods")

            for method in STRUCTURAL_METHODS:

                result = results[method]

                structural_scores[method].append(
                    result["score"]
                )

                structural_audit.append({
                    "repo": row.repo,
                    "commit_id": row.commit_id,
                    "candidate": method,
                    "selected_indices": json.dumps(
                        prepared["selected_candidates"][method]
                    ),
                    **result
                })

            greedy = results["greedy8"]

            calibrated_scores.append(
                calibrate_greedy(
                    greedy["score"],
                    greedy["actual_windows"],
                    calibrator
                )
            )

            if number % 25 == 0:

                print(
                    f"Structural: {number}/{len(records)}",
                    flush=True
                )

    finally:

        del model
        gc.collect()
        torch.cuda.empty_cache()

    for method, scores in structural_scores.items():

        append_scores(method, scores)

    append_scores(
        "greedy8_window_aware",
        calibrated_scores
    )

    predictions = pd.concat(
        outputs,
        ignore_index=True
    )

    if set(predictions["candidate"]) != set(CANDIDATES):
        raise ValueError("Candidate inventory mismatch")

    if len(predictions) != len(records) * 17:
        raise ValueError("Final prediction count mismatch")

    if predictions.duplicated(
        ["repo", "commit_id", "candidate"]
    ).any():
        raise ValueError("Duplicate predictions")

    return predictions, pd.DataFrame(structural_audit)
