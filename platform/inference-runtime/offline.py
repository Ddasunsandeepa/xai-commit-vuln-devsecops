"""Operator-only GraphCodeBERT diagnostics. Native imports occur after verification."""

import argparse
from dataclasses import asdict, dataclass
from importlib.metadata import version
from itertools import islice
import json
import math
import os
from pathlib import Path
import platform
import re
import time

from app.intelligence.recovery.archive import RecoveryError, no_redirect
from app.intelligence.recovery.verification import (
    inspect_safetensors,
    read_json,
    sha256_file,
    validate_configuration,
)

HERE = Path(__file__).resolve().parent
MODEL = "codejit-graphcodebert-code"
VERSION = "research-v3-29d1307"
FILES = {"model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"}
MAX_PATCH = 2 * 1024 * 1024
THRESHOLDS = {"historical_baseline": 0.50, "historical_development": 0.24, "deployment": None}
SYNTHETIC_PATCH = b"""diff --git a/example.py b/example.py
--- a/example.py
+++ b/example.py
@@ -1,2 +1,2 @@
-def calculate(a, b):
+def add_numbers(a, b):
     return a + b
"""


def validate_provenance(reference, model_id, model_version):
    if (model_id, model_version) != (MODEL, VERSION):
        raise RecoveryError("unapproved_model")
    if (reference.get("schema_version"), reference.get("model_id"),
        reference.get("registry_model_version")) != ("2", MODEL, VERSION):
        raise RecoveryError("invalid_provenance")
    hashes = reference.get("historical_artifact_sha256")
    if (not isinstance(hashes, dict) or hashes.keys() != FILES
        or any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
               for value in hashes.values())):
        raise RecoveryError("invalid_provenance")
    return hashes


def verify_checkpoint(directory, model_id, model_version):
    hashes = validate_provenance(read_json(HERE / "trusted-evidence.v2.json"), model_id, model_version)
    directory = no_redirect(directory)
    if not directory.is_dir():
        raise RecoveryError("missing_checkpoint")
    if {entry.name for entry in islice(directory.iterdir(), len(FILES) + 1)} != FILES:
        raise RecoveryError("unexpected_checkpoint_layout")
    for name, digest in hashes.items():
        if sha256_file(directory / name) != digest:
            code = "tokenizer_fingerprint_mismatch" if name.startswith("tokenizer") else "artifact_hash_mismatch"
            raise RecoveryError(code)
    header = inspect_safetensors(directory / "model.safetensors")
    if (header["tensor_count"], header["classifier_num_labels"]) != (201, 2):
        raise RecoveryError("invalid_checkpoint_tensors")
    config = validate_configuration(*(read_json(directory / name) for name in (
        "config.json", "tokenizer_config.json", "tokenizer.json"
    )))
    diagnostic_exceptions = {"checkpoint_num_labels_unverified", "positive_label_mapping_unverified"}
    if set(config["reasons"]) - diagnostic_exceptions:
        raise RecoveryError("incompatible_checkpoint_configuration")
    return directory, hashes


def label_status(attestation, hashes):
    provenance = read_json(HERE / "trusted-evidence.v2.json")
    expected = {
        "schema_version": "1", "model_id": MODEL, "registry_model_version": VERSION,
        "weights_sha256": hashes["model.safetensors"], "config_sha256": hashes["config.json"],
        "evidence_commit": provenance["training_evidence_commit"],
        "source_sha256": provenance["training_source_sha256"],
        "dataset_labels": {"0": "research_negative_label", "1": "research_positive_label"},
    }
    review_fields = {"status", "reviewer", "review_reference"}
    if (attestation.keys() != expected.keys() | review_fields
        or any(attestation[key] != value for key, value in expected.items())):
        raise RecoveryError("invalid_label_attestation")
    status = attestation["status"]
    review = (attestation["reviewer"], attestation["review_reference"])
    if status == "pending" and review == (None, None):
        return status
    if status == "approved" and all(isinstance(item, str) and item.strip() for item in review):
        return status
    raise RecoveryError("invalid_label_review")


@dataclass(frozen=True)
class Coverage:
    raw_patch_bytes: int
    selected_patch_bytes: int
    prefix_token_count: int
    selected_token_count: int
    model_input_tokens: int
    byte_truncated: bool
    token_truncated: bool

    @property
    def raw_token_count(self):
        """Compatibility alias. Counts the selected byte prefix only."""
        return self.prefix_token_count


def preprocess(tokenizer, raw):
    if not isinstance(raw, bytes) or len(raw) > MAX_PATCH:
        raise RecoveryError("invalid_patch_bytes")
    prefix = raw[:32768]
    ids = tokenizer.encode(prefix.decode("utf-8", errors="replace"),
                           add_special_tokens=False, truncation=False, verbose=False)
    selected = ids[:254]
    inputs = [0, *selected, 2]
    return inputs, Coverage(len(raw), len(prefix), len(ids), len(selected), len(inputs),
                            len(raw) > len(prefix), len(ids) > len(selected))


def padding(tokenizer, sequences, return_tensors=None):
    return tokenizer.pad({"input_ids": sequences}, padding=True, return_tensors=return_tensors)


def validate_tokenizer(tokenizer):
    if (len(tokenizer), tokenizer.bos_token_id, tokenizer.eos_token_id,
        tokenizer.pad_token_id, tokenizer.padding_side) != (50265, 0, 2, 1, "right"):
        raise RecoveryError("incompatible_runtime_tokenizer")
    short, _ = preprocess(tokenizer, b"")
    long, _ = preprocess(tokenizer, b"x")
    probe = padding(tokenizer, [short, long])
    if (short != [0, 2] or len(long) != 3
        or probe["input_ids"] != [[0, 2, 1], long]
        or probe["attention_mask"] != [[1, 1, 0], [1, 1, 1]]):
        raise RecoveryError("incompatible_runtime_padding")


def validate_outputs(logits, scores):
    for values in (logits, scores):
        if len(values) != 2 or any(not math.isfinite(value) for value in values):
            raise RecoveryError("invalid_model_output")
    if any(not 0 <= score <= 1 for score in scores) or not math.isclose(sum(scores), 1, abs_tol=1e-6):
        raise RecoveryError("invalid_model_output")


class OfflineModel:
    model_id = MODEL
    model_version = VERSION
    precision = "float32"
    batch_size = 1

    def __init__(self, directory, model_id, model_version, device):
        if device not in ("cpu", "cuda"):
            raise RecoveryError("invalid_device")
        directory, self.hashes = verify_checkpoint(directory, model_id, model_version)
        self.attestation = label_status(read_json(HERE / "label-attestation.v1.json"), self.hashes)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
        import torch
        from transformers import RobertaForSequenceClassification, RobertaTokenizerFast

        if device == "cuda" and not torch.cuda.is_available():
            raise RecoveryError("cuda_unavailable")
        torch.set_num_threads(2)
        offline = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = RobertaTokenizerFast.from_pretrained(str(directory), **offline)
        validate_tokenizer(self.tokenizer)
        model, info = RobertaForSequenceClassification.from_pretrained(
            str(directory), **offline, use_safetensors=True, ignore_mismatched_sizes=False,
            output_loading_info=True,
        )
        loading_checks = {"missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"}
        if not isinstance(info, dict) or not loading_checks <= info.keys() or any(info[key] for key in loading_checks):
            raise RecoveryError("model_loading_key_mismatch")
        if model.config.num_labels != 2 or sum(parameter.numel() for parameter in model.parameters()) != 124647170:
            raise RecoveryError("unexpected_model_dimensions")
        self.torch = torch
        self.model = model.float().to(device).eval()
        self.device = device
        self.runtime = {
            "python": platform.python_version(),
            "architecture": platform.machine(),
            "operator_image_id": os.environ.get("VULNINTEL_DIAGNOSTIC_IMAGE"),
            "packages": {name: version(name) for name in (
                "torch", "transformers", "safetensors", "tokenizers", "numpy", "huggingface-hub"
            )},
            "cuda_build": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        }

    def infer(self, raw):
        inputs, coverage = preprocess(self.tokenizer, raw)
        batch = padding(self.tokenizer, [inputs], return_tensors="pt")
        batch = {key: batch[key].to(self.device) for key in ("input_ids", "attention_mask")}
        if self.device == "cuda":
            self.torch.cuda.synchronize()
            self.torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with self.torch.inference_mode():
            logits = self.model(**batch).logits.float()
            if tuple(logits.shape) != (1, 2):
                raise RecoveryError("invalid_model_output")
            scores = self.torch.softmax(logits, dim=-1)
        logits, scores = logits[0].tolist(), scores[0].tolist()
        elapsed = (time.perf_counter() - start) * 1000
        validate_outputs(logits, scores)
        coverage_report = {**asdict(coverage), "raw_token_count": coverage.raw_token_count}
        return {
            "contract_version": "1", "status": "diagnostic_completed",
            "model_id": MODEL, "model_version": VERSION, "artifact_sha256": self.hashes,
            "runtime": self.runtime, "device": self.device, "precision": self.precision, "batch_size": self.batch_size,
            "coverage": coverage_report, "class_logits": logits, "class_scores": scores,
            "inference_ms": elapsed, "checkpoint_verified": True,
            "peak_gpu_allocated_mib": self.torch.cuda.max_memory_allocated() / 1024**2
            if self.device == "cuda" else None,
            "semantic_label_attestation": self.attestation, "development_replay_verified": False,
            "platform_inference_approved": False, "thresholds": THRESHOLDS,
            "limitations": ["Class scores are uncalibrated.", "Coverage counts bytes and tokens only."],
        }


def main():
    parser = argparse.ArgumentParser(description="Run one synthetic offline checkpoint diagnostic")
    parser.add_argument("--checkpoint", type=Path, default=Path("/checkpoint"))
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    try:
        report = OfflineModel(args.checkpoint, MODEL, VERSION, args.device).infer(SYNTHETIC_PATCH)
    except Exception as exc:
        code = exc.code if isinstance(exc, RecoveryError) else "native_execution_failed"
        print(json.dumps({"status": "failed", "reason_code": code}))
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
