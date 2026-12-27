"""Synthetic tests for the offline stage gates. No ML dependencies required."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from scripts import run_native_prefix_verification as launcher
from native_prefix_worker import historical_padding, load_classifier


class NativePrefixTests(unittest.TestCase):
    def policy(self, stage="parity"):
        checked = launcher.STAGES[:launcher.STAGES.index(stage)]
        return {"schema_version": 1, "stage": stage, "candidate": "codebert_code",
                "profile": "local", "image": launcher.IMAGE, "review_reference": "fixture",
                "inventory_sha256": "a" * 64, "semantic_sha256": None,
                "source_sha256": "c" * 64,
                "resource_envelope": {"peak_reserved_bytes": 3000000, "minimum_free_bytes": 1000000,
                                      "timeout_seconds": 120},
                "prior_receipts": {name: "b" * 64 for name in checked}}

    def test_approval_disallows_other_stage_image_or_missing_receipts(self):
        policy = self.policy()
        launcher.validate_approval(policy, "parity", "codebert_code")
        for changed in ({"stage": "reference"}, {"image": "sha256:" + "c" * 64},
                        {"prior_receipts": {}}, {"candidate": "graphcodebert_code"}):
            with self.assertRaises(ValueError):
                launcher.validate_approval({**policy, **changed}, "parity", "codebert_code")
        policy = self.policy("checkpoint")
        with self.assertRaisesRegex(ValueError, "missing_semantic_review"):
            launcher.validate_approval(policy, "checkpoint", "codebert_code")

    def test_receipts_bind_inventory_and_chain(self):
        policy = self.policy()
        capability = {"stage": "capability", "binding": launcher.binding(policy), "status": "passed",
                      "prior_receipts": {}, "result": {}}
        inventory = {**capability, "stage": "inventory", "prior_receipts": {"capability": "b" * 64}}
        reference = {**capability, "stage": "reference", "prior_receipts":
                     {"capability": "b" * 64, "inventory": "b" * 64}}
        with patch.object(launcher, "read_pinned", side_effect=[json.dumps(item).encode()
                                                               for item in (capability, inventory, reference)]):
            self.assertEqual(set(launcher.approved_receipts(Path("."), policy)), {"capability", "inventory", "reference"})
        with patch.object(launcher, "read_pinned", return_value=json.dumps({**capability, "status": "failed"}).encode()):
            with self.assertRaisesRegex(ValueError, "invalid_stage_receipt_binding"):
                launcher.approved_receipts(Path("."), policy)

    def test_ordered_probability_rows_require_exact_identities(self):
        keys = [("r", "a" * 40), ("r", "b" * 40)]
        rows = [{"repo": repo, "commit_id": commit, "probability": 0.5} for repo, commit in keys]
        self.assertEqual(launcher.ordered_probabilities(rows, keys), [0.5, 0.5])
        for invalid in (rows[:1], rows[::-1], [rows[0], rows[0]], rows + rows[:1],
                        [rows[0], {**rows[1], "repo": "other"}]):
            with self.assertRaisesRegex(ValueError, "replay_identity"):
                launcher.ordered_probabilities(invalid, keys)

    def test_resource_acceptance_requires_shape_headroom_and_timeout(self):
        envelope = self.policy()["resource_envelope"]
        result = {"sample_token_lengths": [5, 256], "peak_reserved_bytes": 2000000,
                  "after_inference_free_bytes": 2000000, "seconds": 10, "estimated_replay_seconds": 100}
        self.assertTrue(launcher.resource_passed(result, envelope))
        for override in ({"sample_token_lengths": [5, 255]}, {"peak_reserved_bytes": 3000001},
                         {"after_inference_free_bytes": 999999}, {"estimated_replay_seconds": 111}):
            self.assertFalse(launcher.resource_passed({**result, **override}, envelope))

    def test_historical_padding_uses_pinned_mask_construction(self):
        raw = subprocess.check_output(["git", "show", "2075d2b:src/codejit_e12_transformer_replay.py"], cwd=BACKEND)
        adapter = SimpleNamespace(pad=Mock(return_value="padded"))
        ids = [[0, 2], [0, 9, 2]]
        self.assertEqual(historical_padding(raw)(adapter, ids), "padded")
        adapter.pad.assert_called_once_with({"input_ids": ids, "attention_mask": [[1, 1], [1, 1, 1]]},
                                            padding=True, return_tensors="pt")
        with self.assertRaisesRegex(ValueError, "historical_replay_source_mismatch"):
            historical_padding(raw + b" ")

    def test_loading_requires_strict_safetensors_diagnostics(self):
        model = Mock()
        model.config.num_labels = 2
        model.to.return_value = model
        model.eval.return_value = model
        clean = {key: [] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")}
        classifier = SimpleNamespace(from_pretrained=Mock(return_value=(model, clean)))
        self.assertIs(load_classifier(Path("checkpoint"), classifier), model)
        classifier.from_pretrained.assert_called_once_with(
            "checkpoint", local_files_only=True, trust_remote_code=False, use_safetensors=True,
            ignore_mismatched_sizes=False, output_loading_info=True,
        )
        classifier.from_pretrained.return_value = model, {**clean, "missing_keys": ["weight"]}
        with self.assertRaisesRegex(ValueError, "native_checkpoint_loading_diagnostics_failed"):
            load_classifier(Path("checkpoint"), classifier)


if __name__ == "__main__":
    unittest.main()
