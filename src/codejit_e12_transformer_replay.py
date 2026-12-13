import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from train_codejit_codebert import build_tokens


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def replay_checkpoint(
    checkpoint,
    records,
    mode,
    max_length,
    message_budget,
    batch_size,
    expected_model_hash,
    expected_tokenizer_hash,
    device="cuda:0",
    precision="fp16"
):

    checkpoint = Path(checkpoint)

    if mode not in {"message", "code", "combined"}:
        raise ValueError("Unsupported input mode")

    if precision not in {"fp16", "fp32"}:
        raise ValueError("Unsupported precision")

    if not 16 <= max_length <= 512:
        raise ValueError("Invalid maximum token length")

    if not 1 <= message_budget < max_length - 4:
        raise ValueError("Invalid message token budget")

    if batch_size < 1:
        raise ValueError("Invalid batch size")

    if sha256(
        checkpoint / "model.safetensors"
    ) != expected_model_hash:
        raise ValueError("Checkpoint fingerprint mismatch")

    if sha256(
        checkpoint / "tokenizer.json"
    ) != expected_tokenizer_hash:
        raise ValueError("Tokenizer fingerprint mismatch")

    required = {
        "repo", "commit_id", "label",
        "message", "code"
    }

    if not required.issubset(records.columns):
        raise ValueError("Missing record columns")

    if records.duplicated(
        ["repo", "commit_id"]
    ).any():
        raise ValueError("Duplicate commit identities")

    if not records["label"].isin([0, 1]).all():
        raise ValueError("Invalid labels")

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
        .to(device)
    )

    model.eval()

    if model.config.num_labels != 2:
        raise ValueError("Expected binary classifier")

    sequences = []
    audit_rows = []

    for row in records.itertuples(index=False):

        ids, message_truncated, code_truncated = (
            build_tokens(
                tokenizer,
                row.message,
                row.code,
                mode,
                max_length,
                message_budget
            )
        )

        if len(ids) > max_length:
            raise ValueError("Token length overflow")

        sequences.append(ids)

        token_hash = hashlib.sha256(
            json.dumps(
                ids,
                separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()

        audit_rows.append({
            "input_tokens": len(ids),
            "message_truncated": bool(message_truncated),
            "code_truncated": bool(code_truncated),
            "input_ids_sha256": token_hash
        })

    scores = []

    try:

        with torch.no_grad():

            for start in range(
                0, len(sequences), batch_size
            ):

                batch_ids = sequences[
                    start:start + batch_size
                ]

                batch = tokenizer.pad(
                    {
                        "input_ids": batch_ids,
                        "attention_mask": [
                            [1] * len(ids)
                            for ids in batch_ids
                        ]
                    },
                    padding=True,
                    return_tensors="pt"
                )

                batch = {
                    key: value.to(device)
                    for key, value in batch.items()
                }

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=(precision == "fp16")
                ):

                    logits = model(**batch).logits

                probabilities = torch.softmax(
                    logits.float(),
                    dim=-1
                )[:, 1]

                scores.extend(
                    probabilities.cpu().tolist()
                )

        scores = np.asarray(
            scores,
            dtype=np.float64
        )

        if len(scores) != len(records):
            raise ValueError("Prediction count mismatch")

        if not np.isfinite(scores).all():
            raise ValueError("Non-finite scores")

        if not (
            (scores >= 0) & (scores <= 1)
        ).all():
            raise ValueError("Invalid probability")

        result = records[
            ["repo", "commit_id", "label"]
        ].reset_index(drop=True).copy()

        result["score"] = scores

        result["prediction"] = (
            scores >= 0.5
        ).astype(int)

        result = pd.concat(
            [
                result,
                pd.DataFrame(audit_rows)
            ],
            axis=1
        )

        return result

    finally:

        del model
        del tokenizer

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
