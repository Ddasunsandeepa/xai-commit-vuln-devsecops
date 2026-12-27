"""Private offline worker for separately approved historical-prefix stages."""
import ast
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from app.intelligence.recovery.verification import parse_json
from authoritative_prefix import (
    BATCH_SIZE, CANDIDATES, PATCH_PREFIX_BYTES, InputApproval, OperatorInventory, UnlabeledCommit,
    approved_identity, prepare_batch, score_cuda_batch, verified_token_builder, verify_runtime_mount,
)

REPLAY_SHA = "95fb94d81a76622cb77e6a40903db4a68baa897eed1c506571c61820a0b192af"
PAYLOAD_LIMIT = 128 * 1024**2


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def historical_padding(source):
    if hashlib.sha256(source).hexdigest() != REPLAY_SHA:
        raise ValueError("historical_replay_source_mismatch")
    call, = (node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "pad"
             and isinstance(node.func.value, ast.Name) and node.func.value.id == "tokenizer")
    code = compile(ast.Expression(call), "<verified historical padding>", "eval")
    return lambda tokenizer, batch_ids: eval(code, {"tokenizer": tokenizer, "batch_ids": batch_ids})


def token_batches(job, tokenizer, inventory, reference):
    build = verified_token_builder(job["sources"])
    records = []
    for row in job["records"]:
        if row.keys() != {"repo", "commit_id", "message", "patch"}:
            raise ValueError("unexpected_worker_input_fields")
        records.append(UnlabeledCommit(row["repo"], row["commit_id"], row["message"],
                                       base64.b64decode(row["patch"], validate=True)))
    if len(records) != 323 or len(inventory.inputs) != len(records):
        raise ValueError("invalid_worker_cohort")
    pad = historical_padding(base64.b64decode(job["replay_source"], validate=True)) if reference else None
    results = []
    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start:start + BATCH_SIZE]
        if reference:
            identities = [approved_identity(row, approval)
                          for row, approval in zip(batch, inventory.inputs[start:start + BATCH_SIZE])]
            ids = [build(tokenizer, row.message, row.patch[:PATCH_PREFIX_BYTES].decode("utf-8", "replace"),
                         inventory.candidate.split("_", 1)[1], 256, 64)[0] for row in batch]
            fields = {key: value.tolist() for key, value in pad(tokenizer, ids).items()}
        else:
            identities, fields = prepare_batch(inventory, tokenizer, build, batch, start // BATCH_SIZE)
            ids = [row[:sum(mask)] for row, mask in zip(fields["input_ids"], fields["attention_mask"])]
        if set(fields) != {"input_ids", "attention_mask"}:
            raise ValueError("unexpected_native_token_fields")
        results.append({"identities": [list(key) for key in identities], "pre_pad_ids": ids, **fields})
    return results


def load_classifier(root, classifier):
    model, info = classifier.from_pretrained(
        str(root), local_files_only=True, trust_remote_code=False, use_safetensors=True,
        ignore_mismatched_sizes=False, output_loading_info=True,
    )
    checks = {"missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"}
    if not isinstance(info, dict) or not checks <= info.keys() or any(info[key] for key in checks):
        raise ValueError("native_checkpoint_loading_diagnostics_failed")
    if model.config.num_labels != 2:
        raise ValueError("expected_binary_classifier")
    return model.to("cuda:0").eval()


def worker(job):
    stage = job["stage"]
    if stage not in {"reference", "parity", "checkpoint", "resources", "replay"} or job["candidate"] not in CANDIDATES:
        raise ValueError("invalid_worker_stage")
    inventory = OperatorInventory(job["candidate"], job["model_version"], tuple(map(tuple, job["runtime_sha256"])),
                                  tuple(InputApproval(**row) for row in job["inputs"]))
    root = verify_runtime_mount(Path("/checkpoint"), inventory)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                      TOKENIZERS_PARALLELISM="false")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
        or torch.cuda.get_device_name(0) != job["device"] or tuple(torch.cuda.get_device_capability(0)) != (7, 5)):
        raise ValueError("approved_cuda_device_unavailable")
    torch.set_float32_matmul_precision("highest")
    if stage != "checkpoint":
        tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True, trust_remote_code=False)
    if stage in {"reference", "parity", "replay"}:
        batches = token_batches(job, tokenizer, inventory, stage == "reference")
        digest = digest_json(batches)
        if stage == "reference":
            return {"batches": batches, "token_reference_sha256": digest}
        if digest != job["token_reference_sha256"]:
            raise ValueError("native_token_or_mask_parity_failed")
        if stage == "parity":
            return {"batches": len(batches), "rows": 323, "token_reference_sha256": digest}
    free, _ = torch.cuda.mem_get_info(0)
    torch.cuda.reset_peak_memory_stats(0)
    start = time.perf_counter()
    model = load_classifier(root, AutoModelForSequenceClassification)
    if stage == "checkpoint":
        return {"loaded": True, "loading_diagnostics": "clean"}
    if stage == "resources":
        import resource
        torch.cuda.synchronize(0)
        after_load, _ = torch.cuda.mem_get_info(0)
        build = verified_token_builder(job["sources"])
        mode = inventory.candidate.split("_", 1)[1]
        samples = [build(tokenizer, "sample " * n, "synthetic " * n, mode, 256, 64)[0] for n in (1, 1024)]
        if len(samples[-1]) != 256:
            raise ValueError("maximum_length_resource_sample_required")
        latencies = []
        for ids in samples:
            fields = tokenizer.pad({"input_ids": [ids] * 4, "attention_mask": [[1] * len(ids)] * 4},
                                   padding=True, return_tensors="pt")
            tick = time.perf_counter()
            score_cuda_batch(torch, model, fields, "cuda:0")
            torch.cuda.synchronize(0)
            latencies.append(time.perf_counter() - tick)
        after_inference, _ = torch.cuda.mem_get_info(0)
        return {"idle_free_bytes": free, "after_load_free_bytes": after_load,
                "after_inference_free_bytes": after_inference,
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
                "short_batch_seconds": latencies[0], "max_batch_seconds": latencies[1],
                "estimated_replay_seconds": 81 * max(latencies),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "seconds": time.perf_counter() - start, "sample_token_lengths": list(map(len, samples))}
    scores = []
    for batch in batches:
        tensors = {key: torch.tensor(batch[key], dtype=torch.long) for key in ("input_ids", "attention_mask")}
        scores.extend({"repo": repo, "commit_id": commit, "probability": score}
                      for (repo, commit), score in zip(batch["identities"],
                                                     score_cuda_batch(torch, model, tensors, "cuda:0"), strict=True))
    return {"predictions": scores, "token_reference_sha256": digest}


if __name__ == "__main__":
    try:
        raw = sys.stdin.buffer.read(PAYLOAD_LIMIT + 1)
        if len(raw) > PAYLOAD_LIMIT:
            raise ValueError("worker_payload_limit")
        print(json.dumps(worker(parse_json(raw)), allow_nan=False))
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__}))
        raise SystemExit(2)
