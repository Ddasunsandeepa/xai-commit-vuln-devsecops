"""Compare historical Git preprocessing with the authentic tokenizer in one runtime."""
import ast
import base64
import hashlib
import json
import os
from pathlib import Path
import sys

from app.intelligence.recovery.archive import RecoveryError
from app.intelligence.recovery.verification import parse_json, read_json
from offline import HERE, MODEL, VERSION, padding, preprocess, validate_tokenizer, verify_checkpoint

TRAINING = "src/train_codejit_codebert.py"
LOADER = "src/run_codejit_large_baselines.py"
SOURCE_PATHS = (TRAINING, LOADER)
FIXTURES = (
    b"", b"x", b"diff --git a/a b/a\n+line\n",
    "\u00e9\u4e2d\U0001f600".encode(), b"a\xffb",
    b"a" * 32767 + "\u00e9\u4e2d".encode(),
    b"a" * 32769, b"x " * 400,
)


def verified_sources(payload):
    policy = read_json(HERE / "trusted-evidence.v2.json")
    if not isinstance(payload, dict) or payload.keys() != set(SOURCE_PATHS):
        raise RecoveryError("unexpected_historical_sources")
    sources = {}
    for name in SOURCE_PATHS:
        raw = base64.b64decode(payload[name], validate=True)
        if hashlib.sha256(raw).hexdigest() != policy["training_source_sha256"][name]:
            raise RecoveryError("historical_source_hash_mismatch")
        sources[name] = ast.parse(raw, filename=name)
    return sources


def execute(node, scope):
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<verified historical source>", "exec"), scope)


class RecordingTokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def encode(self, text, **options):
        self.text = text
        self.ids = self.tokenizer.encode(text, **options)
        return self.ids


def check_parity(tokenizer, torch, sources):
    validate_tokenizer(tokenizer)
    tokenizer = RecordingTokenizer(tokenizer)
    scope = {"tokenizer": tokenizer, "torch": torch}
    for name in ("build_tokens", "collate"):
        execute(next(node for node in ast.walk(sources[TRAINING])
                     if isinstance(node, ast.FunctionDef) and node.name == name), scope)
    byte_selection = next(node for node in ast.walk(sources[LOADER])
                          if isinstance(node, ast.Assign) and any(
                              isinstance(target, ast.Name) and target.id == "selected" for target in node.targets))
    sequences = []
    byte_truncations = token_truncations = 0
    for raw in FIXTURES:
        scope.update(raw=raw, max_patch_bytes=32768)
        execute(byte_selection, scope)
        expected, _, truncated = scope["build_tokens"](tokenizer, "", scope["selected"], "code", 256, 64)
        historical_ids = tokenizer.ids
        actual, coverage = preprocess(tokenizer, raw)
        if (actual != expected or tokenizer.ids != historical_ids or tokenizer.text != scope["selected"]
            or (actual[0], actual[-1]) != (0, 2)
            or coverage.raw_patch_bytes != len(raw) or coverage.selected_patch_bytes != min(len(raw), 32768)
            or coverage.prefix_token_count != len(historical_ids)
            or coverage.selected_token_count != len(actual) - 2 or coverage.model_input_tokens != len(actual)
            or coverage.byte_truncated != (len(raw) > 32768) or coverage.token_truncated != truncated
            or (raw in (FIXTURES[4], FIXTURES[5]) and "\ufffd" not in tokenizer.text)):
            raise RecoveryError("native_tokenizer_parity_mismatch")
        byte_truncations += coverage.byte_truncated
        token_truncations += coverage.token_truncated
        sequences.append(actual)
    shapes = []
    for batch in (sequences[:4], sequences):
        historical = scope["collate"]([(ids, 0) for ids in batch])
        actual = padding(tokenizer, batch, return_tensors="pt")
        shape = list(actual["input_ids"].shape)
        if (shape != [len(batch), max(map(len, batch))]
            or not all(torch.equal(actual[key], historical[key]) for key in ("input_ids", "attention_mask"))):
            raise RecoveryError("native_padding_parity_mismatch")
        shapes.append(shape)
    return {"fixtures": len(sequences), "byte_truncations": byte_truncations,
            "token_truncations": token_truncations, "padded_shapes": shapes}


def main():
    stage = "historical_source"
    try:
        payload = sys.stdin.buffer.read(256 * 1024 + 1)
        if len(payload) > 256 * 1024:
            raise RecoveryError("historical_source_payload_too_large")
        sources = verified_sources(parse_json(payload))
        stage = "checkpoint_verification"
        directory, _ = verify_checkpoint(Path("/checkpoint"), MODEL, VERSION)
        stage = "tokenizer_loading"
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        import torch
        import transformers
        import tokenizers
        tokenizer = transformers.RobertaTokenizerFast.from_pretrained(
            str(directory), local_files_only=True, trust_remote_code=False,
        )
        stage = "preprocessing_comparison"
        result = check_parity(tokenizer, torch, sources)
    except Exception as exc:
        code = exc.code if isinstance(exc, RecoveryError) else "native_tokenizer_parity_failed"
        print(json.dumps({"status": "failed", "reason_code": code, "stage": stage,
                          "exception_type": type(exc).__name__}))
        return 2
    print(json.dumps({"status": "same_runtime_tokenizer_parity_passed", **result,
                      "transformers": transformers.__version__, "tokenizers": tokenizers.__version__}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
