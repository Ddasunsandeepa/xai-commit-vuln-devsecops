"""Operator-only historical prefix contracts and pure verification helpers."""
import ast
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re

from app.intelligence.recovery.archive import no_redirect
from app.intelligence.recovery.verification import parse_json, sha256_file
from tokenizer_parity import TRAINING, execute, verified_sources

PROFILE = "historical_prefix"
BATCH_SIZE = 4
VALIDATION_ROWS = 323
PATCH_PREFIX_BYTES = 32768
TOLERANCE = 0.0001
THRESHOLD = 0.5
CANDIDATES = frozenset(f"{family}_{mode}" for family in ("codebert", "graphcodebert")
                       for mode in ("message", "code", "combined"))
RUNTIME_FILES = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}
FIELDS = {"input_ids", "attention_mask"}


def unavailable_result(record):
    if (record.candidate not in CANDIDATES or record.category != "transformers"
        or record.version != "e12-original-v1" or PROFILE not in record.profiles):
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


@dataclass(frozen=True)
class OperatorInventory:
    candidate: str
    version: str
    runtime_sha256: tuple[tuple[str, str], ...]
    inputs: tuple[InputApproval, ...]


def load_operator_inventory(raw, *, trusted_sha256, record, canonical_identities):
    """Pins and canonical identities arrive from the operator, outside requests."""
    expected = unavailable_result(record)
    if len(raw) > 1024**2 or hashlib.sha256(raw).hexdigest() != trusted_sha256:
        raise ValueError("untrusted_operator_inventory")
    payload = parse_json(raw)
    if (not isinstance(payload, dict) or payload.keys() != {
            "candidate", "model_version", "artifact_sha256", "subset", "review_status", "inputs"}
        or any(payload[key] != expected[key] for key in ("candidate", "model_version", "artifact_sha256"))
        or payload["subset"] != "validation" or payload["review_status"] != "approved"
        or not isinstance(payload["inputs"], list)):
        raise ValueError("invalid_operator_inventory")
    pins = {name.removeprefix("runtime/"): digest for name, digest in expected["artifact_sha256"].items()}
    if pins.keys() != RUNTIME_FILES or any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in pins.values()):
        raise ValueError("invalid_runtime_fingerprints")
    try:
        records = tuple(InputApproval(**entry) for entry in payload["inputs"])
    except TypeError:
        raise ValueError("invalid_operator_inventory_record") from None
    for row in records:
        if (not isinstance(row.repo, str) or not re.fullmatch(r"[^\s\x00-\x1f\x7f]{1,512}", row.repo)
            or not isinstance(row.commit_id, str) or not re.fullmatch(r"[0-9a-f]{40}", row.commit_id)
            or not isinstance(row.review_reference, str) or not row.review_reference.strip()
            or any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                   for digest in (row.message_sha256, row.patch_sha256, row.extraction_evidence_sha256))):
            raise ValueError("invalid_operator_inventory_record")
    identities = tuple((row.repo, row.commit_id) for row in records)
    if (len(identities) != VALIDATION_ROWS or identities != tuple(canonical_identities)
        or identities != tuple(sorted(set(identities)))):
        raise ValueError("incomplete_or_noncanonical_inventory")
    return OperatorInventory(record.candidate, record.version, tuple(sorted(pins.items())), records)


def verify_runtime_mount(root, inventory):
    if len(inventory.runtime_sha256) != len(RUNTIME_FILES) or dict(inventory.runtime_sha256).keys() != RUNTIME_FILES:
        raise ValueError("invalid_runtime_fingerprints")
    root = no_redirect(Path(root))
    if not root.is_dir() or {path.name for path in root.iterdir()} != RUNTIME_FILES:
        raise ValueError("unexpected_runtime_mount_contents")
    for filename, digest in inventory.runtime_sha256:
        if sha256_file(root / filename) != digest:
            raise ValueError("runtime_checkpoint_fingerprint_mismatch")
    return root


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
        or not re.fullmatch(r"[0-9a-f]{40}", record.commit_id)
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


def prepare_batch(inventory, tokenizer, build_tokens, records, batch_index):
    if type(batch_index) is not int or batch_index < 0:
        raise ValueError("invalid_candidate_or_batch")
    start = batch_index * BATCH_SIZE
    approvals = inventory.inputs[start:start + BATCH_SIZE]
    if inventory.candidate not in CANDIDATES or not approvals or len(records) != len(approvals):
        raise ValueError("invalid_candidate_or_batch")
    identities = tuple(approved_identity(record, approval) for record, approval in zip(records, approvals))
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate_commit_identity")
    mode = inventory.candidate.split("_", 1)[1]
    rows = [build_tokens(tokenizer, record.message,
                         record.patch[:PATCH_PREFIX_BYTES].decode("utf-8", errors="replace"),
                         mode, 256, 64)[0] for record in records]
    if any(not 2 <= len(row) <= 256 for row in rows):
        raise ValueError("invalid_sequence_length")
    fields = tokenizer.pad({"input_ids": rows, "attention_mask": [[1] * len(row) for row in rows]},
                           padding=True, return_tensors=None)
    width = max(map(len, rows))
    expected_ids = [row + [tokenizer.pad_token_id] * (width - len(row)) for row in rows]
    expected_masks = [[1] * len(row) + [0] * (width - len(row)) for row in rows]
    if set(fields) != FIELDS or fields["input_ids"] != expected_ids or fields["attention_mask"] != expected_masks:
        raise ValueError("historical_padding_mismatch")
    return identities, fields


def score_cuda_batch(torch, model, tensors, device):
    """Forward contract for a future approved native loader. No loading or CPU fallback."""
    if not isinstance(device, str) or not re.fullmatch(r"cuda:[0-9]+", device) or not torch.cuda.is_available():
        raise ValueError("historical_cuda_runtime_unavailable")
    if set(tensors) != FIELDS:
        raise ValueError("unexpected_historical_tensor_fields")
    ids, masks = tensors["input_ids"], tensors["attention_mask"]
    shape = tuple(ids.shape)
    if (len(shape) != 2 or not 1 <= shape[0] <= BATCH_SIZE or not 2 <= shape[1] <= 256
        or tuple(masks.shape) != shape or model.training
        or any(tensor.dtype != torch.long or str(tensor.device) != "cpu" for tensor in (ids, masks))
        or any(str(parameter.device) != device for parameter in model.parameters())):
        raise ValueError("invalid_historical_forward_batch")
    rows = shape[0]
    mask_rows = masks.tolist()
    if (not any(all(mask) for mask in mask_rows) or any(
        any(value not in (0, 1) for value in mask) or sum(mask) < 2 or mask != sorted(mask, reverse=True)
        for mask in mask_rows)):
        raise ValueError("invalid_historical_attention_mask")
    batch = {name: value.to(device) for name, value in tensors.items()}
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = model(**batch).logits
    if tuple(logits.shape) != (rows, 2):
        raise ValueError("invalid_historical_logits")
    if not torch.isfinite(logits).all().item():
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


def compare_ordered(candidate, reference, canonical_identities):
    if not candidate or len(candidate) != len(reference):
        raise ValueError("replay_row_count_mismatch")
    identities = [row.identity for row in candidate]
    if (len(set(identities)) != len(identities) or identities != list(canonical_identities)
        or identities != [row.identity for row in reference]):
        raise ValueError("replay_identity_or_order_mismatch")
    for actual, expected in zip(candidate, reference):
        if (actual.input_ids != expected.input_ids or actual.attention_mask != expected.attention_mask
            or len(actual.input_ids) != len(actual.attention_mask) or not 2 <= len(actual.input_ids) <= 256
            or any(type(token) is not int or token < 0 for token in actual.input_ids)
            or any(type(mask) is not int or mask not in (0, 1) for mask in actual.attention_mask)
            or sum(actual.attention_mask) < 2
            or list(actual.attention_mask) != sorted(actual.attention_mask, reverse=True)):
            raise ValueError("replay_token_or_mask_mismatch")
    for start in range(0, len(candidate), BATCH_SIZE):
        batch = candidate[start:start + BATCH_SIZE]
        width = max(sum(row.attention_mask) for row in batch)
        if any(len(row.input_ids) != width for row in batch):
            raise ValueError("replay_batch_padding_mismatch")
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
