"""Synthetic historical-prefix and development evidence checks without native ML."""
import base64
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch as mock_patch

BACKEND = Path(__file__).resolve().parents[1]
RUNTIME = BACKEND.parent / "inference-runtime"
sys.path[:0] = [str(BACKEND), str(RUNTIME)]

import authoritative_prefix as prefix
from tokenizer_parity import SOURCE_PATHS
from scripts.audit_development_extraction import audit_pair
from scripts.verify_prefix_evidence import ManifestEntry, verify_manifest, verify_predictions
from app.intelligence.scientific_registry import load_scientific_registry


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class Tokenizer:
    bos_token_id = 0
    eos_token_id = 2
    pad_token_id = 1

    def encode(self, value, **options):
        assert options == {"add_special_tokens": False, "truncation": False, "verbose": False}
        return [ord(char) + 3 for char in value]

    def pad(self, fields, *, padding, return_tensors):
        assert padding and return_tensors is None
        width = max(map(len, fields["input_ids"]))
        return {name: [row + [fill] * (width - len(row)) for row in fields[name]]
                for name, fill in (("input_ids", 1), ("attention_mask", 0))}


class HistoricalPrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        commit = "d5026083bc4869c7cb9e1117de96c9f004252b8b"
        cls.payload = {path: base64.b64encode(subprocess.check_output(
            ["git", "show", f"{commit}:{path}"], cwd=BACKEND)).decode() for path in SOURCE_PATHS}
        cls.builder = staticmethod(prefix.verified_token_builder(cls.payload))
        cls.registry = load_scientific_registry()

    def record(self, message="m", patch=b"p", commit="deadbee"):
        commit = commit.ljust(40, "0")
        return (prefix.UnlabeledCommit("example/repo", commit, message, patch),
                prefix.InputApproval("example/repo", commit, sha(message.encode()), sha(patch),
                                     "a" * 64, "synthetic review"))

    def approved(self, candidate, approvals):
        record = self.registry.find(candidate)
        result = prefix.unavailable_result(record)
        payload = {key: result[key] for key in ("candidate", "model_version", "artifact_sha256")}
        payload.update(subset="validation", review_status="approved", inputs=[asdict(row) for row in approvals])
        raw = json.dumps(payload).encode()
        canonical = tuple(sorted({(row.repo, row.commit_id) for row in approvals}))
        with mock_patch.object(prefix, "VALIDATION_ROWS", len(approvals)):
            return prefix.load_operator_inventory(raw, trusted_sha256=sha(raw), record=record,
                                                  canonical_identities=canonical)

    def prepare(self, candidate, *pairs):
        records, approvals = zip(*pairs)
        return prefix.prepare_batch(self.approved(candidate, approvals), Tokenizer(), self.builder, records, 0)[1]

    def test_all_six_special_tokens_padding_masks(self):
        expected = {"message": [0, 112, 2], "code": [0, 115, 2], "combined": [0, 112, 2, 2, 115, 2]}
        for candidate in sorted(prefix.CANDIDATES):
            with self.subTest(candidate=candidate):
                mode = candidate.split("_")[1]
                scores = self.prepare(candidate, self.record(), self.record("", b"", "deadbef"))
                self.assertEqual(scores["input_ids"][0], expected[mode])
                self.assertEqual(scores["attention_mask"][0], [1] * len(expected[mode]))
                self.assertEqual(scores["attention_mask"][1], [1, 1, 1, 1, 0, 0] if mode == "combined" else [1, 1, 0])

    def test_message_budget_reallocation_and_utf8_boundary(self):
        fields = self.prepare("codebert_combined", self.record("m" * 260, b"p"))
        self.assertEqual(fields["input_ids"][0], [0, *([112] * 251), 2, 2, 115, 2])
        fields = self.prepare("codebert_combined", self.record("m" * 260, b"p" * 260))
        self.assertEqual(fields["input_ids"][0], [0, *([112] * 64), 2, 2, *([115] * 188), 2])
        # A tokenizer with short output lets the byte-boundary replacement reach the token assertion.
        class LastTokenizer(Tokenizer):
            def encode(self, value, **options):
                return super().encode(value[-1:], **options)
        record, approval = self.record(patch=b"x" * 32767 + "é".encode())
        plan = self.approved("graphcodebert_code", [approval])
        _, fields = prefix.prepare_batch(plan, LastTokenizer(), self.builder, [record], 0)
        self.assertEqual(fields["input_ids"], [[0, ord("\ufffd") + 3, 2]])

    def test_approval_and_source_tampering_rejected(self):
        row, approval = self.record()
        with self.assertRaisesRegex(ValueError, "unapproved_input"):
            self.prepare("codebert_code", (replace(row, patch=b"tampered"), approval))
        with self.assertRaisesRegex(ValueError, "noncanonical_inventory"):
            self.prepare("codebert_code", (row, approval), (row, approval))
        with self.assertRaisesRegex(ValueError, "Unknown scientific artifact candidate"):
            self.prepare("../checkpoint", (row, approval))
        with self.assertRaisesRegex(ValueError, "source_hash_mismatch"):
            prefix.verified_token_builder({**self.payload, SOURCE_PATHS[0]: "YQ=="})

    def test_replay_requires_exact_order_tokens_and_masks(self):
        first = prefix.ReplayRow(("a", "1"), (0, 2), (1, 1), 0.5)
        second = replace(first, identity=("b", "2"), probability=0.2)
        ref = (first, second)
        canonical = (first.identity, second.identity)
        good = prefix.compare_ordered((replace(first, probability=0.49999), second), ref, canonical)
        self.assertTrue(good["numerical_acceptance"])
        self.assertEqual(good["classification_disagreements"], 1)
        bad = prefix.compare_ordered((first, replace(second, probability=0.3)), ref, canonical)
        self.assertFalse(bad["numerical_acceptance"])
        self.assertEqual(bad["classification_disagreements"], 0)
        for modified in (replace(first, input_ids=(0, 3)), replace(first, attention_mask=(0, 1))):
            with self.assertRaisesRegex(ValueError, "token_or_mask_mismatch"):
                prefix.compare_ordered((modified, second), ref, canonical)
        with self.assertRaisesRegex(ValueError, "identity_or_order"):
            prefix.compare_ordered((second, first), ref, canonical)
        with self.assertRaisesRegex(ValueError, "identity_or_order"):
            prefix.compare_ordered((first,), (first,), canonical)
        with self.assertRaisesRegex(ValueError, "invalid_replay_probability"):
            prefix.compare_ordered((replace(first, probability=float("nan")), second), ref, canonical)

    def test_inventory_pins_and_canonical_final_batch(self):
        pairs = [self.record(commit=f"{index:040x}") for index in range(5)]
        records, approvals = map(tuple, zip(*pairs))
        plan = self.approved("codebert_code", approvals)
        with self.assertRaisesRegex(ValueError, "invalid_candidate_or_batch"):
            prefix.prepare_batch(plan, Tokenizer(), self.builder, records[:3], 0)
        with self.assertRaisesRegex(ValueError, "unapproved_input"):
            prefix.prepare_batch(plan, Tokenizer(), self.builder, records[1:5], 0)
        self.assertEqual(len(prefix.prepare_batch(plan, Tokenizer(), self.builder, records[:4], 0)[0]), 4)
        self.assertEqual(len(prefix.prepare_batch(plan, Tokenizer(), self.builder, records[-1:], 1)[0]), 1)
        with self.assertRaisesRegex(ValueError, "untrusted_operator_inventory"):
            prefix.load_operator_inventory(b"{}", trusted_sha256="0" * 64,
                                           record=self.registry.find("codebert_code"), canonical_identities=())

    def test_unexpected_tensor_and_padding_fields_rejected(self):
        row, approval = self.record()
        plan = self.approved("codebert_code", [approval])
        class UnsafeTokenizer(Tokenizer):
            def pad(self, *args, **kwargs):
                return {**super().pad(*args, **kwargs), "labels": [0]}
        with self.assertRaisesRegex(ValueError, "padding_mismatch"):
            prefix.prepare_batch(plan, UnsafeTokenizer(), self.builder, (row,), 0)
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
        with self.assertRaisesRegex(ValueError, "unexpected_historical_tensor_fields"):
            prefix.score_cuda_batch(torch, None, {"labels": [0]}, "cuda:0")

    def test_unavailable_result_and_no_cpu_fallback(self):
        registry = load_scientific_registry()
        result = prefix.unavailable_result(registry.find("codebert_code"))
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(len(result["artifact_sha256"]), 4)
        self.assertEqual(result["platform_approval"], "disabled")
        with self.assertRaisesRegex(ValueError, "cuda_runtime_unavailable"):
            prefix.score_cuda_batch(None, None, {}, "cpu")

    def test_pinned_evidence_rejects_ineligible_rows(self):
        repo, commit = "o/r", "a" * 40
        key = sha(f"{repo}\0{commit}".encode())[:24]
        manifest = (f"repo,commit_id,label,subset,patch_valid,patch_path,patch_bytes,status\n"
                    f"{repo},{commit},1,validation,true,reports/codejit_extraction_v1/records/{key}.diff.gz,1,ok\n").encode()
        allocation = verify_manifest(manifest, sha(manifest), "validation", 1, 1)
        prediction = f"repo,commit_id,label,probability_positive,predicted\n{repo},{commit},1,0.7,1\n".encode()
        pin = SimpleNamespace(size=len(prediction), sha256=sha(prediction))
        self.assertTrue(verify_predictions(prediction, pin, allocation)["canonical_order"])
        with self.assertRaisesRegex(ValueError, "manifest_fingerprint"):
            verify_manifest(manifest, "0" * 64, "validation", 1, 1)
        with self.assertRaisesRegex(ValueError, "prediction_fingerprint"):
            verify_predictions(prediction.replace(b"0.7", b"0.8"), pin, allocation)
        malformed = manifest.replace(b",1,ok\n", b",1\n")
        with self.assertRaisesRegex(ValueError, "csv_width"):
            verify_manifest(malformed, sha(malformed), "validation", 1, 1)

    def test_extraction_hashes_exact_message_and_rejects_long_gzip(self):
        repo, commit, key = "o/r", "a" * 40, "b" * 24
        patch = b"diff --git a/a b/a\n"
        metadata = {"repo": repo, "commit_id": commit, "label": 1, "status": "ok", "split": "train",
                    "patch_path": f"reports/codejit_extraction_v1/records/{key}.diff.gz",
                    "diff_bytes": len(patch), "diff_sha256": sha(patch), "message": " exact\n"}
        with tempfile.TemporaryDirectory() as temp:
            records = Path(temp).resolve()
            (records / f"{key}.json").write_text(json.dumps(metadata), encoding="utf-8")
            path = records / f"{key}.diff.gz"
            path.write_bytes(gzip.compress(patch))
            entry = ManifestEntry("1", key, len(patch))
            result = audit_pair(records, (repo, commit), entry)
            self.assertEqual(result["observed_historical_message_sha256"], sha(b" exact\n"))
            self.assertEqual(result["observed_patch_sha256"], sha(patch))
            path.write_bytes(gzip.compress(patch + b"extra"))
            with self.assertRaisesRegex(ValueError, "patch_length_mismatch"):
                audit_pair(records, (repo, commit), entry)


if __name__ == "__main__":
    unittest.main()
