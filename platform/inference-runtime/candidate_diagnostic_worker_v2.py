"""Private, offline diagnostic worker. Inputs contain no ground-truth labels."""
import ast
import base64
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

from app.intelligence.recovery.verification import parse_json
from authoritative_prefix import (
    CANDIDATES, PATCH_PREFIX_BYTES, InputApproval, OperatorInventory, UnlabeledCommit,
    approved_identity, verified_token_builder, verify_runtime_mount,
)
from platform_worker import PAYLOAD_LIMIT, REPLAY_SHA, digest_json, worker


def settings(torch):
    return {
        "device": torch.cuda.get_device_name(0), "compute_capability": torch.cuda.get_device_capability(0),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "sdpa": {name: getattr(torch.backends.cuda, f"{name}_sdp_enabled")()
                 for name in ("flash", "mem_efficient", "math", "cudnn")},
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def candidate_mode(candidate):
    if candidate not in CANDIDATES:
        raise ValueError("unknown_historical_candidate")
    return candidate.split("_", 1)[1]


def historical(job, torch):
    import numpy as np
    import pandas as pd
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    inventory = OperatorInventory(job["candidate"], job["model_version"], tuple(map(tuple, job["runtime_sha256"])),
                                  tuple(InputApproval(**row) for row in job["inputs"]))
    checkpoint = verify_runtime_mount(Path("/checkpoint"), inventory)
    source = base64.b64decode(job["historical_source"], validate=True)
    if hashlib.sha256(source).hexdigest() != REPLAY_SHA:
        raise ValueError("historical_source_mismatch")
    functions = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
                 and node.name in {"sha256", "replay_checkpoint"}]
    scope = dict(Path=Path, hashlib=hashlib, json=json, gc=gc, np=np, pd=pd, torch=torch,
                 AutoTokenizer=AutoTokenizer, AutoModelForSequenceClassification=AutoModelForSequenceClassification,
                 build_tokens=verified_token_builder(job["sources"]))
    exec(compile(ast.Module(body=functions, type_ignores=[]), "<pinned historical replay>", "exec"), scope)
    rows = []
    for raw, approval in zip(job["records"], inventory.inputs, strict=True):
        if raw.keys() != {"repo", "commit_id", "message", "patch"}:
            raise ValueError("unexpected_worker_input_fields")
        row = UnlabeledCommit(raw["repo"], raw["commit_id"], raw["message"],
                              base64.b64decode(raw["patch"], validate=True))
        approved_identity(row, approval)
        # The original function validates and copies this column but does not use it for scoring.
        rows.append({"repo": row.repo, "commit_id": row.commit_id, "label": 0, "message": row.message,
                     "code": row.patch[:PATCH_PREFIX_BYTES].decode("utf8", "replace")})
    if len(rows) != 323:
        raise ValueError("invalid_historical_validation_count")
    mode = candidate_mode(inventory.candidate)
    pins = dict(inventory.runtime_sha256)
    scored = scope["replay_checkpoint"](checkpoint, pd.DataFrame(rows), mode, 256, 64, 4,
                                        pins["model.safetensors"], pins["tokenizer.json"], "cuda:0", "fp16")
    if scored["input_ids_sha256"].tolist() != job["unpadded_id_sha256"]:
        raise ValueError("historical_input_token_mismatch")
    return [{"repo": row.repo, "commit_id": row.commit_id, "probability": row.score}
            for row in scored.itertuples(index=False)]


def diagnostic(payload):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                      TOKENIZERS_PARALLELISM="false")
    import torch
    import transformers
    from unittest.mock import patch

    path, job = payload["path"], payload["job"]
    if (path not in {"historical", "platform", "repeat"} or job["candidate"] not in CANDIDATES
        or not torch.cuda.is_available() or torch.cuda.device_count() != 1
        or torch.cuda.get_device_name(0) != job["device"] or torch.cuda.get_device_capability(0) != (7, 5)):
        raise ValueError("invalid_diagnostic_binding")
    torch.set_float32_matmul_precision("highest")
    before = settings(torch)
    first_forward = {}
    batch_index = 0
    original = transformers.AutoModelForSequenceClassification.from_pretrained

    def observe(module, args, kwargs):
        nonlocal batch_index
        fields = {key: value.tolist() for key, value in kwargs.items() if key in ("input_ids", "attention_mask")}
        if (set(kwargs) != {"input_ids", "attention_mask"} or batch_index >= len(job["padded_batch_sha256"])
            or digest_json(fields) != job["padded_batch_sha256"][batch_index]):
            raise ValueError("diagnostic_forward_token_or_mask_mismatch")
        batch_index += 1
        if first_forward:
            return
        first_forward.update(
            model_class=type(module).__name__, attention=getattr(module.config, "_attn_implementation", None),
            parameter_dtypes=sorted({str(value.dtype) for value in module.parameters()}),
            parameter_devices=sorted({str(value.device) for value in module.parameters()}),
            training=module.training, gradients=torch.is_grad_enabled(),
            autocast=torch.is_autocast_enabled("cuda"), autocast_dtype=str(torch.get_autocast_dtype("cuda")),
            forward_fields=sorted(kwargs), input_shape=list(kwargs["input_ids"].shape),
        )

    def load(*args, **kwargs):
        outcome = original(*args, **kwargs)
        model = outcome[0] if isinstance(outcome, tuple) else outcome
        model.register_forward_pre_hook(observe, with_kwargs=True)
        return outcome

    with patch.object(transformers.AutoModelForSequenceClassification, "from_pretrained", side_effect=load):
        if path == "historical":
            predictions = historical(job, torch)
        else:
            result = worker(job)
            predictions = result["predictions"]
            if result["token_reference_sha256"] != job["token_reference_sha256"]:
                raise ValueError("platform_token_reference_mismatch")
    torch.cuda.synchronize(0)
    if not first_forward or batch_index != 81:
        raise ValueError("diagnostic_forward_count_mismatch")
    return {"path": path, "predictions": predictions, "backend": before, "first_forward": first_forward,
            "transformers": transformers.__version__, "predictions_sha256": digest_json(predictions)}


if __name__ == "__main__":
    try:
        raw = sys.stdin.buffer.read(PAYLOAD_LIMIT + 1)
        if len(raw) > PAYLOAD_LIMIT:
            raise ValueError("diagnostic_payload_limit")
        print(json.dumps(diagnostic(parse_json(raw)), allow_nan=False))
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__}))
        raise SystemExit(2)
