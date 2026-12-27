"""CPU-only checks for the private package and replay gates."""
import importlib.util
from io import BytesIO
from pathlib import Path
import stat
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile, ZipInfo

SCRIPT = Path(__file__).resolve().parents[2] / "inference-runtime/kaggle_compatibility_replay.py"
SPEC = importlib.util.spec_from_file_location("kaggle_compatibility_replay", SCRIPT)
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


class KaggleReplayTest(unittest.TestCase):
    def test_imported_version_controls_gate_with_conflicting_metadata(self):
        versions = {"torch": "2.11.0+cu130", "transformers": "5.20.2", "tokenizers": "0.23.3",
                    "safetensors": "0.8.0", "huggingface-hub": "1.33.0", "numpy": "2.1.3",
                    "pandas": "2.3.3", "scikit-learn": "1.6.1", "triton": "3.6.0"}
        identities = {name: {"imported": {"version": version, "file": "/site/package.py"},
                             "distributions": []} for name, version in versions.items()}
        numpy = identities["numpy"]
        numpy["distributions"] = [{"version": "2.1.3"}, {"version": "1.26.4"}]
        evidence = {"package_identities": identities}
        replay.validate_imported_packages(evidence)
        numpy["distributions"].reverse()
        replay.validate_imported_packages(evidence)
        numpy["imported"]["version"] = "1.26.4"
        with self.assertRaisesRegex(ValueError, "unexpected_imported_version: numpy"):
            replay.validate_imported_packages(evidence)
        numpy["imported"] = {"error_type": "ImportError"}
        with self.assertRaisesRegex(ValueError, "unexpected_imported_version: numpy"):
            replay.validate_imported_packages(evidence)

    def test_zip_rejects_unsafe_entry_before_extraction(self):
        cases = [("../escape", stat.S_IFREG), ("unsafe", stat.S_IFLNK),
                 ("C:/absolute", stat.S_IFREG), ("a\\b", stat.S_IFREG)]
        for name, mode in cases:
            with self.subTest(name=name):
                buffer = BytesIO()
                with ZipFile(buffer, "w") as archive:
                    for index in range(20):
                        archive.writestr(str(index), b"")
                    entry = ZipInfo(name.replace("\\", "~"))
                    entry.create_system = 3
                    entry.external_attr = mode << 16
                    archive.writestr(entry, b"")
                raw = buffer.getvalue().replace(b"a~b", b"a\\b")
                target = Mock()
                with (patch.object(replay, "file_sha", return_value=replay.sha(raw)),
                      patch.object(replay, "ZipFile", return_value=ZipFile(BytesIO(raw))),
                      self.assertRaisesRegex(ValueError, "unsafe_archive_member")):
                    replay.verify_archive(Path("test.zip"), replay.sha(raw), target)
                target.mkdir.assert_not_called()

    def test_package_stream_rejects_wrong_length_and_digest(self):
        raw = b"payload"
        pin = {"bytes": len(raw), "sha256": replay.sha(raw)}
        replay.verify_stream(BytesIO(raw), pin)
        with self.assertRaisesRegex(ValueError, "payload_size_exceeded"):
            replay.verify_stream(BytesIO(raw + b"x"), pin)
        with self.assertRaisesRegex(ValueError, "payload_fingerprint_mismatch"):
            replay.verify_stream(BytesIO(b"PAYLOAD"), pin)

    def test_adapter_maps_only_docker_mount(self):
        root = Path("staging")
        self.assertEqual(replay.mapped_path(root, "/checkpoint"), root / "runtime")
        self.assertEqual(replay.mapped_path(root, "other/config.json"), Path("other/config.json"))

    def test_parity_gate_is_exact(self):
        digest = "a" * 64
        payload = {"result": {"batches": 81, "rows": 323, "token_reference_sha256": digest},
                   "seconds": 3, "reference_sha256": digest,
                   "memory": {"idle_free_bytes": 10**9, "end_free_bytes": 10**9,
                              "peak_reserved_bytes": 10**9, "peak_allocated_bytes": 9*10**8}}
        replay.validate_stage("parity", payload, [], digest)
        payload["result"]["token_reference_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "token_or_mask_parity_failed"):
            replay.validate_stage("parity", payload, [], digest)
