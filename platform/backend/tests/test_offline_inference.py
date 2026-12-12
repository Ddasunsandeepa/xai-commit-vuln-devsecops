"""Stdlib-only tests, also runnable directly when backend pytest is unavailable."""
import ast
import base64
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from unittest.mock import Mock

BACKEND = Path(__file__).resolve().parents[1]
RUNTIME = BACKEND.parent / "inference-runtime"
sys.path[:0] = [str(BACKEND), str(RUNTIME)]

import offline
import replay
import tokenizer_parity
from app.intelligence.recovery.archive import RecoveryError


def git_blob(commit, path):
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=BACKEND)


def extract(node, scope):
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<historical Git blob>", "exec"), scope)


class Tokenizer:
    bos_token_id, eos_token_id, pad_token_id = 0, 2, 1
    padding_side = "right"

    def __len__(self):
        return 50265

    def encode(self, text, **options):
        assert options == dict(add_special_tokens=False, truncation=False, verbose=False)
        self.text = text
        return [ord(character) + 3 for character in text]

    def pad(self, batch, padding, return_tensors):
        assert padding
        width = max(map(len, batch["input_ids"]))
        return {
            "input_ids": [row + [1] * (width - len(row)) for row in batch["input_ids"]],
            "attention_mask": [[1] * len(row) + [0] * (width - len(row)) for row in batch["input_ids"]],
        }


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.reference = offline.read_json(RUNTIME / "trusted-evidence.v2.json")
        self.hashes = self.reference["historical_artifact_sha256"]

    def test_e11_pins_and_provenance_version(self):
        evidence = json.loads(git_blob(self.reference["evidence_commit"], self.reference["evidence_path"]))
        self.assertEqual(self.hashes, dict(zip(
            ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"),
            (evidence["provenance"]["checkpoint_weights_sha256"],
             evidence["provenance"]["checkpoint_config_sha256"],
             evidence["implementation_hashes"]["tokenizer_json"],
             evidence["implementation_hashes"]["tokenizer_config"]),
        )))
        with self.assertRaisesRegex(RecoveryError, "invalid_provenance"):
            offline.validate_provenance({**self.reference, "schema_version": "1"}, offline.MODEL, offline.VERSION)
        with self.assertRaisesRegex(RecoveryError, "unapproved_model"):
            offline.validate_provenance(self.reference, offline.MODEL, "other")

    def test_raw_hash_mismatch_and_extra_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            reference = {**self.reference, "historical_artifact_sha256": {}}
            for name in offline.FILES:
                (directory / name).write_bytes(b"{}\n")
                reference["historical_artifact_sha256"][name] = hashlib.sha256(b"{}\n").hexdigest()
            with patch.object(offline, "read_json", return_value=reference):
                (directory / "tokenizer.json").write_bytes(b"{}\r\n")
                with self.assertRaisesRegex(RecoveryError, "tokenizer_fingerprint_mismatch"):
                    offline.verify_checkpoint(directory, offline.MODEL, offline.VERSION)
                (directory / "tokenizer.json").write_bytes(b"{}\n")
                (directory / "model.safetensors").write_bytes(b"altered")
                with self.assertRaisesRegex(RecoveryError, "artifact_hash_mismatch"):
                    offline.verify_checkpoint(directory, offline.MODEL, offline.VERSION)
                (directory / "pytorch_model.bin").touch()
                with self.assertRaisesRegex(RecoveryError, "unexpected_checkpoint_layout"):
                    offline.verify_checkpoint(directory, offline.MODEL, offline.VERSION)

    def test_label_attestation(self):
        entry = offline.read_json(RUNTIME / "label-attestation.v1.json")
        for path, digest in entry["source_sha256"].items():
            self.assertEqual(hashlib.sha256(git_blob(entry["evidence_commit"], path)).hexdigest(), digest)
        pending = {**entry, "status": "pending", "reviewer": None, "review_reference": None}
        approved = {**pending, "status": "approved", "reviewer": "Synthetic reviewer",
                    "review_reference": "synthetic-review"}
        self.assertEqual(offline.label_status(pending, self.hashes), "pending")
        self.assertEqual(offline.label_status(approved, self.hashes), "approved")
        for field, value in {
            "model_id": "other", "registry_model_version": "other", "config_sha256": "0" * 64,
            "weights_sha256": "0" * 64, "dataset_labels": {"0": "safe", "1": "vulnerable"},
            "evidence_commit": "0" * 40, "source_sha256": {},
        }.items():
            with self.subTest(field=field), self.assertRaisesRegex(RecoveryError, "invalid_label_attestation"):
                offline.label_status({**approved, field: value}, self.hashes)
        for field, value in {"reviewer": " ", "review_reference": None, "status": "unknown"}.items():
            with self.subTest(field=field), self.assertRaisesRegex(RecoveryError, "invalid_label_review"):
                offline.label_status({**approved, field: value}, self.hashes)

    def test_native_parity_rejects_modified_historical_sources(self):
        sources = {name: base64.b64encode(git_blob(self.reference["training_evidence_commit"], name)).decode()
                   for name in tokenizer_parity.SOURCE_PATHS}
        self.assertEqual(set(tokenizer_parity.verified_sources(sources)), sources.keys())
        sources[tokenizer_parity.LOADER] = base64.b64encode(b"raise RuntimeError()").decode()
        with self.assertRaisesRegex(RecoveryError, "historical_source_hash_mismatch"):
            tokenizer_parity.verified_sources(sources)

    def test_historical_token_and_padding_parity(self):
        entry = offline.read_json(RUNTIME / "label-attestation.v1.json")
        training = ast.parse(git_blob(entry["evidence_commit"], "src/train_codejit_codebert.py"))
        loader = ast.parse(git_blob(entry["evidence_commit"], "src/run_codejit_large_baselines.py"))
        tokenizer = Tokenizer()
        torch = SimpleNamespace(long="long", tensor=lambda labels, dtype: labels)
        scope = {"tokenizer": tokenizer, "torch": torch}
        for name in ("build_tokens", "collate"):
            extract(next(node for node in ast.walk(training)
                         if isinstance(node, ast.FunctionDef) and node.name == name), scope)
        selected = next(node for node in ast.walk(loader) if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == "selected" for target in node.targets))
        sequences = []
        for raw in (b"", b"x", offline.SYNTHETIC_PATCH, "é中".encode(),
                    b"x" * 32767 + "é中".encode(), b"x" * 32769, b"x" * 255):
            with self.subTest(size=len(raw)):
                scope.update(raw=raw, max_patch_bytes=32768)
                extract(selected, scope)
                expected, _, truncated = scope["build_tokens"](tokenizer, "", scope["selected"], "code", 256, 64)
                actual, coverage = offline.preprocess(tokenizer, raw)
                self.assertEqual(tokenizer.text, scope["selected"])
                self.assertEqual(actual, expected)
                self.assertEqual(coverage.prefix_token_count, len(scope["selected"]))
                self.assertEqual(coverage.raw_token_count, coverage.prefix_token_count)
                self.assertEqual(coverage.token_truncated, truncated)
                self.assertEqual(coverage.byte_truncated, len(raw) > 32768)
                self.assertEqual(offline.preprocess(tokenizer, raw), (actual, coverage))
                sequences.append(actual)
        historical = scope["collate"]([(sequence, 0) for sequence in sequences])
        historical.pop("labels")
        self.assertEqual(offline.padding(tokenizer, sequences), historical)
        offline.validate_tokenizer(tokenizer)

    def test_diagnostic_outputs(self):
        offline.validate_outputs([0.1, -0.1], [0.6, 0.4])
        for logits, scores in (([float("inf"), 1], [0.5, 0.5]),
                               ([0, 1], [float("nan"), 0.5]), ([0], [1]), ([0, 1], [1, 1])):
            with self.assertRaisesRegex(RecoveryError, "invalid_model_output"):
                offline.validate_outputs(logits, scores)

    def test_native_loading_constraints_and_key_rejection(self):
        torch = SimpleNamespace(set_num_threads=Mock())
        tokenizer_loader = Mock(return_value=Tokenizer())
        model_loader = Mock(return_value=(None, {"missing_keys": {"classifier.weight"}}))
        transformers = SimpleNamespace(
            RobertaTokenizerFast=SimpleNamespace(from_pretrained=tokenizer_loader),
            RobertaForSequenceClassification=SimpleNamespace(from_pretrained=model_loader),
        )
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
             patch.dict(offline.os.environ), \
             patch.object(offline, "verify_checkpoint", return_value=(RUNTIME, self.hashes)):
            with self.assertRaisesRegex(RecoveryError, "model_loading_key_mismatch"):
                offline.OfflineModel(RUNTIME, offline.MODEL, offline.VERSION, "cpu")
            self.assertEqual(offline.os.environ["HF_HUB_OFFLINE"], "1")
        tokenizer_loader.assert_called_once_with(str(RUNTIME), local_files_only=True, trust_remote_code=False)
        model_loader.assert_called_once_with(str(RUNTIME), local_files_only=True, trust_remote_code=False,
                                            use_safetensors=True, ignore_mismatched_sizes=False,
                                            output_loading_info=True)

    def replay_policy(self, pins, output):
        return replay.ReplayApproval(
            cohort=replay.COHORT, review_reference="synthetic-job", manifest=pins[0],
            predictions=pins[1], patches=pins[2], provenance=pins[3],
            extraction_review_reference="synthetic-extraction", numerical_review_reference="synthetic-numerical",
            model_id=offline.MODEL, model_version=offline.VERSION, artifact_sha256=self.hashes,
            max_absolute_difference=replay.E11_TOLERANCE, device="cpu", precision="float32",
            batch_size=1, runtime={}, evidence_output=output,
        )

    def replay_model(self):
        return SimpleNamespace(attestation="approved", model_id=offline.MODEL, model_version=offline.VERSION,
                               device="cpu", runtime={}, precision="float32", batch_size=1,
                               hashes=self.hashes, infer=Mock(return_value={"class_scores": [0.6, 0.4]}))

    def test_replay_gates_before_opening_files(self):
        names = ("manifest", "predictions", "patches", "provenance")
        inputs = {name: RUNTIME / name for name in names}
        pins = [replay.FileApproval(path, digest) for path, digest in zip(
            inputs.values(), (replay.MANIFEST_HASH, replay.PREDICTION_HASH, "0" * 64, "1" * 64))]
        approval = self.replay_policy(pins, RUNTIME / "unused.json")
        model = self.replay_model()
        with patch.object(replay, "safe_open") as open_file:
            with self.assertRaisesRegex(RecoveryError, "unauthorized_replay_allocation"):
                replay.replay(model, approval=replace(approval, cohort="test"), **inputs)
            with self.assertRaisesRegex(RecoveryError, "unauthorized_replay_path"):
                replay.replay(model, approval=approval, **{**inputs, "patches": RUNTIME / "other"})
            for policy in (replace(approval, max_absolute_difference=0.5),
                           replace(approval, numerical_review_reference="")):
                with self.assertRaisesRegex(RecoveryError, "unapproved_numerical_acceptance_policy"):
                    replay.replay(model, approval=policy, **inputs)
            for policy in (replace(approval, precision="float16"), replace(approval, batch_size=8),
                           replace(approval, runtime={"other": True}), replace(approval, artifact_sha256={})):
                with self.assertRaisesRegex(RecoveryError, "replay_policy_precondition_failed"):
                    replay.replay(model, approval=policy, **inputs)
            model.attestation = "pending"
            with self.assertRaisesRegex(RecoveryError, "replay_policy_precondition_failed"):
                replay.replay(model, approval=approval, **inputs)
            open_file.assert_not_called()
        report = replay.compare({"example": 0.41}, {"example": 0.40}, 0.0001)
        self.assertFalse(report["numerical_acceptance"])
        self.assertEqual(set(report["classification_agreement"].values()), {1.0})

    def test_synthetic_replay_and_fixture_hash_failure(self):
        raw = offline.SYNTHETIC_PATCH
        manifest = f"repo,commit_id,label,patch_bytes,patch_valid,subset\nexample,abc,0,{len(raw)},true,validation\n".encode()
        proof = {"schema_version": "1", "cohort": replay.COHORT,
                 "validation_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                 "extraction_review_reference": "synthetic-extraction", "records": [
                     {"repo": "example", "commit_id": "abc", "patch_sha256": hashlib.sha256(raw).hexdigest(),
                      "extraction_evidence_sha256": "f" * 64},
                 ]}
        contents = (
            manifest,
            b"repo,commit_id,label,predicted,probability_positive\nexample,abc,0,0,0.4\n",
            json.dumps({"cohort": replay.COHORT, "records": [
                {"repo": "example", "commit_id": "abc", "patch_base64": base64.b64encode(raw).decode()}
            ]}).encode(),
            json.dumps(proof).encode(),
        )
        with tempfile.TemporaryDirectory() as temporary:
            names = ("manifest", "predictions", "patches", "provenance")
            paths = tuple(Path(temporary) / (name + ".fixture") for name in names)
            for path, content in zip(paths, contents):
                path.write_bytes(content)
            pinned = tuple(replay.FileApproval(path, hashlib.sha256(content).hexdigest())
                           for path, content in zip(paths, contents))
            output = Path(temporary) / "result.json"
            approval = self.replay_policy(pinned, output)
            model = self.replay_model()
            inputs = dict(zip(names, paths))
            with patch.multiple(replay, ROWS=1, REPOSITORIES=1,
                                MANIFEST_HASH=pinned[0].sha256, PREDICTION_HASH=pinned[1].sha256):
                wrong_subset = manifest.replace(b",validation\n", b",other\n")
                paths[0].write_bytes(wrong_subset)
                wrong_manifest = replay.FileApproval(paths[0], hashlib.sha256(wrong_subset).hexdigest())
                with patch.object(replay, "MANIFEST_HASH", wrong_manifest.sha256):
                    with self.assertRaisesRegex(RecoveryError, "invalid_validation_manifest"):
                        replay.replay(model, approval=replace(approval, manifest=wrong_manifest), **inputs)
                model.infer.assert_not_called()
                paths[0].write_bytes(manifest)
                tampered = contents[2].replace(base64.b64encode(raw), base64.b64encode(raw[:-1] + b"x"))
                paths[2].write_bytes(tampered)
                replaced = replace(approval, patches=replay.FileApproval(paths[2], hashlib.sha256(tampered).hexdigest()))
                with self.assertRaisesRegex(RecoveryError, "patch_provenance_mismatch"):
                    replay.replay(model, approval=replaced, **inputs)
                model.infer.assert_not_called()
                paths[2].write_bytes(contents[2])
                result = replay.replay(model, approval=approval, **inputs)
                self.assertTrue(result["numerical_acceptance"])
                self.assertFalse(result["platform_inference_approved"])
                model.infer.assert_called_once_with(raw)
                record, = json.loads(output.read_bytes())["records"]
                self.assertEqual((record["candidate_score"], record["absolute_difference"]), (0.4, 0))
                self.assertNotIn("patch_base64", record)
                with self.assertRaisesRegex(RecoveryError, "invalid_replay_evidence_output"):
                    replay.replay(model, approval=approval, **inputs)
                paths[2].write_bytes(b"{}")
                with self.assertRaisesRegex(RecoveryError, "replay_fixture_hash_mismatch"):
                    replay.replay(model, approval=replace(approval, evidence_output=output.with_stem("other")), **inputs)
                model.infer.assert_called_once()


if __name__ == "__main__":
    unittest.main()
