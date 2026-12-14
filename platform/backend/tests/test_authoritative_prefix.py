"""Synthetic historical-prefix and development evidence checks without native ML."""
import base64
from dataclasses import replace
import hashlib
from pathlib import Path
import subprocess
import sys
import unittest
from types import SimpleNamespace

BACKEND = Path(__file__).resolve().parents[1]
RUNTIME = BACKEND.parent / "inference-runtime"
sys.path[:0] = [str(BACKEND), str(RUNTIME)]

import authoritative_prefix as prefix
from tokenizer_parity import SOURCE_PATHS
from scripts.verify_prefix_evidence import verify_manifest, verify_predictions
from app.intelligence.scientific_registry import load_scientific_registry


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class Tokenizer:
    bos_token_id = 0
    eos_token_id = 2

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

    def record(self, message="m", patch=b"p", commit="deadbee"):
        return (prefix.UnlabeledCommit("example/repo", commit, message, patch),
                prefix.InputApproval("example/repo", commit, sha(message.encode()), sha(patch),
                                     "a" * 64, "synthetic review"))

    def prepare(self, candidate, *pairs):
        records, approvals = zip(*pairs)
        return prefix.prepare_batch(candidate, Tokenizer(), self.builder, records, approvals)[1]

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
        _, fields = prefix.prepare_batch("graphcodebert_code", LastTokenizer(), self.builder, [record], [approval])
        self.assertEqual(fields["input_ids"], [[0, ord("\ufffd") + 3, 2]])

    def test_approval_and_source_tampering_rejected(self):
        row, approval = self.record()
        with self.assertRaisesRegex(ValueError, "unapproved_input"):
            self.prepare("codebert_code", (replace(row, patch=b"tampered"), approval))
        with self.assertRaisesRegex(ValueError, "duplicate_commit"):
            self.prepare("codebert_code", (row, approval), (row, approval))
        with self.assertRaisesRegex(ValueError, "invalid_candidate_or_batch"):
            self.prepare("../checkpoint", (row, approval))
        with self.assertRaisesRegex(ValueError, "source_hash_mismatch"):
            prefix.verified_token_builder({**self.payload, SOURCE_PATHS[0]: "YQ=="})

    def test_replay_requires_exact_order_tokens_and_masks(self):
        first = prefix.ReplayRow(("a", "1"), (0, 2), (1, 1), 0.5)
        second = replace(first, identity=("b", "2"), probability=0.2)
        ref = (first, second)
        good = prefix.compare_ordered((replace(first, probability=0.49999), second), ref)
        self.assertTrue(good["numerical_acceptance"])
        self.assertEqual(good["classification_disagreements"], 1)
        bad = prefix.compare_ordered((first, replace(second, probability=0.3)), ref)
        self.assertFalse(bad["numerical_acceptance"])
        self.assertEqual(bad["classification_disagreements"], 0)
        for modified in (replace(first, input_ids=(0, 3)), replace(first, attention_mask=(0, 1))):
            with self.assertRaisesRegex(ValueError, "token_or_mask_mismatch"):
                prefix.compare_ordered((modified, second), ref)
        with self.assertRaisesRegex(ValueError, "identity_or_order"):
            prefix.compare_ordered((second, first), ref)

    def test_unavailable_result_and_no_cpu_fallback(self):
        registry = load_scientific_registry()
        result = prefix.unavailable_result(registry.find("codebert_code"))
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(len(result["artifact_sha256"]), 4)
        self.assertEqual(result["platform_approval"], "disabled")
        with self.assertRaisesRegex(ValueError, "cuda_runtime_unavailable"):
            prefix.score_cuda_batch(None, None, {}, "cpu")

    def test_pinned_evidence_rejects_ineligible_rows(self):
        key = sha(b"r\0abc")[:24]
        manifest = (f"repo,commit_id,label,subset,patch_valid,patch_path\n"
                    f"r,abc,1,validation,true,reports/codejit_extraction_v1/records/{key}.diff.gz\n").encode()
        allocation = verify_manifest(manifest, sha(manifest), "validation", 1, 1)
        prediction = b"repo,commit_id,label,probability_positive,predicted\nr,abc,1,0.7,1\n"
        pin = SimpleNamespace(size=len(prediction), sha256=sha(prediction))
        self.assertTrue(verify_predictions(prediction, pin, allocation)["canonical_order"])
        with self.assertRaisesRegex(ValueError, "manifest_fingerprint"):
            verify_manifest(manifest, "0" * 64, "validation", 1, 1)
        with self.assertRaisesRegex(ValueError, "prediction_fingerprint"):
            verify_predictions(prediction.replace(b"0.7", b"0.8"), pin, allocation)


if __name__ == "__main__":
    unittest.main()
