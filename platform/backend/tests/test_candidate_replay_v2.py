"""CPU tests for candidate-aware policy, transport, references and scoring gates."""
import ast
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "scripts"))
import prepare_candidate_replay_v2 as host

r = host.replay


def fixture(candidate="graphcodebert_combined", scope=r.REFERENCE):
    names = r.COMMON | r.RUNTIME
    if scope == r.REFERENCE:
        names -= {"runtime/model.safetensors"}
    else:
        names |= r.REPLAY_MEMBERS
    files = {name: {"bytes": 0, "sha256": r.sha(b"")} for name in names}
    return {"schema_version": 2, "scope": scope, "candidate": candidate, "mode": r.CANDIDATES[candidate],
            "model_version": r.VERSION, "runtime_sha256": dict.fromkeys(r.RUNTIME, r.sha(b"")),
            "host_only_pins": {}, "files": files}


class CandidateReplayTests(unittest.TestCase):
    def test_all_six_modes_and_cross_candidate_policy(self):
        for candidate, mode in r.CANDIDATES.items():
            manifest = fixture(candidate)
            policy = r.policy_template(manifest, "archive", "manifest")
            self.assertEqual(mode, candidate.split("_")[1])
            r.validate_bindings(policy, manifest)
            with self.assertRaisesRegex(ValueError, "execution_policy_binding_mismatch"):
                r.validate_bindings(policy, fixture("graphcodebert_code") if mode != "code"
                                    else fixture("graphcodebert_message"))
            with self.assertRaisesRegex(ValueError, "candidate_manifest_identity_mismatch"):
                r.validate_bindings(policy, {**manifest, "mode": "unknown"})
        with self.assertRaisesRegex(ValueError, "candidate_manifest_identity_mismatch"):
            r.validate_bindings(policy, {**manifest, "candidate": "unregistered"})

    def test_legacy_policy_and_reference_scope_cannot_authorize_replay(self):
        with patch.object(r, "load_pinned_policy", return_value=({"schema_version": 1}, {})):
            with self.assertRaisesRegex(ValueError, "invalid_candidate_approval_scope"):
                r.load_approval(None, None, None)
        policy = r.policy_template(fixture(), "archive", "manifest")
        with self.assertRaisesRegex(ValueError, "execution_policy_binding_mismatch"):
            r.validate_bindings(policy, fixture(scope=r.REPLAY))

    def test_cross_candidate_checkpoint_and_reference_rejected(self):
        manifest = fixture(scope=r.REPLAY)
        policy = r.policy_template(manifest, "archive", "manifest")
        name = "runtime/model.safetensors"
        manifest["files"][name]["sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "candidate_manifest_membership_mismatch"):
            r.validate_bindings(policy, manifest)
        old = {"binding": r.reference_binding(fixture("graphcodebert_code")), "batches": []}
        for mode in ("combined", "message"):
            with self.assertRaisesRegex(ValueError, "cross_candidate_reference_binding"):
                r.bound_reference(old, fixture(f"graphcodebert_{mode}"), [])

    def test_transport_original_manifest_and_member_pins(self):
        manifest = fixture()
        raw = r.canonical(manifest)
        policy = r.policy_template(manifest, "archive", r.sha(raw))
        for tamper, message in ((None, None), (r.MANIFEST, "manifest_fingerprint_mismatch"),
                                ("reviewed/inventory.json", "archive_inventory_mismatch")):
            data = BytesIO()
            with ZipFile(data, "w") as archive:
                archive.writestr(r.MANIFEST, raw + (b" " if tamper == r.MANIFEST else b""))
                for name in manifest["files"]:
                    archive.writestr(name, b"x" if name == tamper else b"")
            with (patch.object(r, "file_sha", side_effect=lambda path: "archive" if path is None
                                                            else host.l.sha(path.read_bytes())),
                  patch.object(r, "ZipFile", return_value=ZipFile(BytesIO(data.getvalue())))):
                if message:
                    with self.assertRaisesRegex(ValueError, message):
                        r.verify_archive(None, policy)
                else:
                    self.assertEqual(r.verify_archive(None, policy), manifest)

    def test_original_token_builder_preserves_modes_and_redistribution(self):
        raw = subprocess.check_output(
            ["git", "show", "d5026083bc4869c7cb9e1117de96c9f004252b8b:src/train_codejit_codebert.py"],
            cwd=host.l.ROOT)
        self.assertEqual(r.sha(raw), "ed48b8c4341f5c7dd43fdfe489995a6842e7a34f5cdadde0bd6e3a5b7c1d6b8e")
        builder, = [node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef)
                    and node.name == "build_tokens"]
        scope = {}
        exec(compile(ast.Module(body=[builder], type_ignores=[]), "<pinned token builder>", "exec"), scope)
        tokenize = scope["build_tokens"]
        tokenizer = Mock(bos_token_id=0, eos_token_id=2)
        tokenizer.encode.side_effect = lambda text, **_: list(text.encode())
        self.assertEqual(tokenize(tokenizer, "m" * 300, "c", "message", 256, 64)[0], [0]+[109]*254+[2])
        self.assertEqual(tokenize(tokenizer, "m", "c" * 300, "code", 256, 64)[0], [0]+[99]*254+[2])
        combined = tokenize(tokenizer, "m" * 300, "c" * 300, "combined", 256, 64)[0]
        self.assertEqual(combined, [0]+[109]*64+[2,2]+[99]*188+[2])
        short = tokenize(tokenizer, "m" * 300, "c", "combined", 256, 64)[0]
        self.assertEqual(short, [0]+[109]*251+[2,2,99,2])

    def test_receipt_index_policy_isolation_and_numerical_gate(self):
        root = Mock()
        index = r.canonical({"policy_sha256": "foreign", "files": {}})
        root.__truediv__ = Mock(return_value=Mock(read_bytes=Mock(return_value=index)))
        with self.assertRaisesRegex(ValueError, "export_inventory_mismatch"):
            r.verify_export(root, r.sha(index), "approved", [], [], {}, {}, fixture())
        exact = host.comparison([0.499, 0.501], [0.499, 0.501])
        self.assertEqual(exact["outside_tolerance"], 0)
        failure = host.comparison([0.49999], [0.50001])
        self.assertEqual(failure["outside_tolerance"], 0)
        self.assertEqual(failure["classification_disagreements"], 1)
        self.assertEqual(host.comparison([0.4], [0.401])["outside_tolerance"], 1)
