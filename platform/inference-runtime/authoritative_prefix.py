"""Operator-only historical prefix contracts and pure verification helpers."""
import ast
from dataclasses import dataclass
import hashlib
import math
import re

from tokenizer_parity import TRAINING, execute, verified_sources

PROFILE = "historical_prefix"
BATCH_SIZE = 4
PATCH_PREFIX_BYTES = 32768
TOLERANCE = 0.0001
THRESHOLD = 0.5
CANDIDATES = frozenset(f"{family}_{mode}" for family in ("codebert", "graphcodebert")
                       for mode in ("message", "code", "combined"))


def unavailable_result(record):
    if record.candidate not in CANDIDATES or record.category != "transformers" or PROFILE not in record.profiles:
        raise ValueError("unapproved_transformer_candidate")
    return {
        "status": "unavailable", "reason_code": "runtime_and_semantic_review_pending",
        "candidate": record.candidate, "model_version": record.version, "profile": PROFILE,
        "artifact_sha256": {pin.destination: pin.sha256 for pin in record.files
                            if pin.destination.startswith("runtime/")},
        "development_replay": "unverified", "platform_approval": "disabled",
    }


@dataclass(frozen=True)
class UnlabeledCommit:
    repo: str
    commit_id: str
    message: str
    patch: bytes


@dataclass(frozen=True)
class InputApproval:
    repo: str
    commit_id: str
    message_sha256: str
    patch_sha256: str
    extraction_evidence_sha256: str
    review_reference: str


def verified_token_builder(source_payload):
    sources = verified_sources(source_payload)
    node, = (node for node in sources[TRAINING].body
             if isinstance(node, ast.FunctionDef) and node.name == "build_tokens")
    scope = {}
    execute(node, scope)
    return scope["build_tokens"]


def approved_identity(record, approval):
    if (type(record) is not UnlabeledCommit or not isinstance(record.repo, str)
        or not 0 < len(record.repo) <= 512 or not isinstance(record.commit_id, str)
        or not re.fullmatch(r"[0-9a-f]{7,64}", record.commit_id)
        or not isinstance(record.message, str) or len(record.message) > 65536
        or not isinstance(record.patch, bytes) or len(record.patch) > 2 * 1024**2):
        raise ValueError("invalid_unlabeled_input")
    identity = record.repo, record.commit_id
    message = record.message.encode("utf-8")
    if (len(message) > 65536 or identity != (approval.repo, approval.commit_id)
        or not approval.review_reference.strip()
        or not re.fullmatch(r"[0-9a-f]{64}", approval.extraction_evidence_sha256)
        or hashlib.sha256(message).hexdigest() != approval.message_sha256
        or hashlib.sha256(record.patch).hexdigest() != approval.patch_sha256):
        raise ValueError("unapproved_input_provenance")
    return identity


def prepare_batch(candidate, tokenizer, build_tokens, records, approvals):
    if candidate not in CANDIDATES or not 1 <= len(records) <= BATCH_SIZE or len(records) != len(approvals):
        raise ValueError("invalid_candidate_or_batch")
    identities = tuple(approved_identity(record, approval) for record, approval in zip(records, approvals))
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate_commit_identity")
    mode = candidate.split("_", 1)[1]
    rows = [build_tokens(tokenizer, record.message,
                         record.patch[:PATCH_PREFIX_BYTES].decode("utf-8", errors="replace"),
                         mode, 256, 64)[0] for record in records]
    if any(not 2 <= len(row) <= 256 for row in rows):
        raise ValueError("invalid_sequence_length")
    fields = tokenizer.pad({"input_ids": rows, "attention_mask": [[1] * len(row) for row in rows]},
                           padding=True, return_tensors=None)
    return identities, fields


def score_cuda_batch(torch, model, tensors, device):
    """Forward contract for a future approved native loader. No loading or CPU fallback."""
    if not isinstance(device, str) or not re.fullmatch(r"cuda:[0-9]+", device) or not torch.cuda.is_available():
        raise ValueError("historical_cuda_runtime_unavailable")
    rows = len(tensors["input_ids"])
    if not 1 <= rows <= BATCH_SIZE or model.training:
        raise ValueError("invalid_historical_forward_batch")
    batch = {name: value.to(device) for name, value in tensors.items()}
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = model(**batch).logits
    if tuple(logits.shape) != (rows, 2):
        raise ValueError("invalid_historical_logits")
    scores = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
        raise ValueError("invalid_historical_probability")
    return scores


@dataclass(frozen=True)
class ReplayRow:
    identity: tuple[str, str]
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    probability: float


def compare_ordered(candidate, reference):
    if not candidate or len(candidate) != len(reference):
        raise ValueError("replay_row_count_mismatch")
    identities = [row.identity for row in candidate]
    if len(set(identities)) != len(identities) or identities != [row.identity for row in reference]:
        raise ValueError("replay_identity_or_order_mismatch")
    for actual, expected in zip(candidate, reference):
        if (actual.input_ids != expected.input_ids or actual.attention_mask != expected.attention_mask
            or len(actual.input_ids) != len(actual.attention_mask) or not 2 <= len(actual.input_ids) <= 256
            or any(mask not in (0, 1) for mask in actual.attention_mask)):
            raise ValueError("replay_token_or_mask_mismatch")
    if any(not math.isfinite(row.probability) or not 0 <= row.probability <= 1
           for rows in (candidate, reference) for row in rows):
        raise ValueError("invalid_replay_probability")
    differences = [abs(actual.probability - expected.probability) for actual, expected in zip(candidate, reference)]
    return {
        "rows": len(differences), "tolerance": TOLERANCE,
        "max_absolute_difference": max(differences),
        "mean_absolute_difference": math.fsum(differences) / len(differences),
        "numerical_acceptance": max(differences) <= TOLERANCE,
        "classification_disagreements": sum((actual.probability >= THRESHOLD) != (expected.probability >= THRESHOLD)
                                            for actual, expected in zip(candidate, reference)),
    }
