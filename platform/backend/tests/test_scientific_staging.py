"""Synthetic staging tests. Never copy a real model archive."""
from contextlib import redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.intelligence.scientific_registry import Candidate, FilePin, ScientificRegistry, load_scientific_registry, pinned_blob
from scripts import stage_scientific_artifacts as staging


class StagingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "artifacts"
        self.archive = self.base / "synthetic.zip"
        self.contents = {"bundle/config.json": b"{}\n", "bundle/validation_predictions.csv": b"synthetic\n"}
        self.item = Candidate("codebert_code", "codebert", "code", "fixture", "transformers", "transformers", tuple(
            FilePin(name, f"{area}/{name.split('/')[1]}", len(raw), hashlib.sha256(raw).hexdigest())
            for (name, raw), area in zip(self.contents.items(), ("runtime", "development"))
        ), ("historical_prefix",))
        self.registry = ScientificRegistry((self.item,), "", 0, {}, {})

    def make_archive(self, entries=None):
        with warnings.catch_warnings(), zipfile.ZipFile(self.archive, "w") as archive:
            warnings.simplefilter("ignore", UserWarning)
            for name, content in (self.contents.items() if entries is None else entries):
                archive.writestr(name, content)
        raw = self.archive.read_bytes()
        return replace(self.registry, archive_bytes=len(raw), archive_sha256=hashlib.sha256(raw).hexdigest())

    def stage_archive(self, registry):
        with staging.verified_archive(self.archive, registry) as source:
            return staging.stage(self.root, self.item, source, registry.archive_sha256)

    def test_valid_idempotent_and_states(self):
        registry = self.make_archive()
        self.assertEqual(staging.status(self.root, self.item, registry)["availability"], "missing")
        self.assertEqual(self.stage_archive(registry), "staged_verified")
        self.assertEqual(self.stage_archive(registry), "already_verified")
        status = staging.status(self.root, self.item, registry)
        self.assertEqual((status["availability"], status["artifact_integrity"]), ("staged", "verified"))
        self.assertEqual((status["runtime_compatibility"], status["development_replay"], status["platform_approval"]),
                         ("unverified", "unverified", "disabled"))
        target = staging.destination(self.root, self.item)
        self.assertEqual((target / "runtime/config.json").read_bytes(), b"{}\n")
        portable = (target / "provenance/receipt.json").read_text(encoding="utf8")
        self.assertNotIn(str(self.base), portable)
        (target / "runtime/config.json").write_bytes(b"xx\n")
        self.assertEqual(staging.status(self.root, self.item, registry)["artifact_integrity"], "rejected")

    def test_missing_archive(self):
        with self.assertRaises(FileNotFoundError):
            self.stage_archive(self.registry)

    def test_incorrect_archive_hash(self):
        registry = replace(self.make_archive(), archive_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "archive_fingerprint_mismatch"):
            self.stage_archive(registry)

    def test_missing_member(self):
        registry = self.make_archive(list(self.contents.items())[:1])
        with self.assertRaisesRegex(ValueError, "incomplete_authoritative_archive"):
            self.stage_archive(registry)

    def test_wrong_member_digest_cleans_temporary_staging(self):
        entries = list(self.contents.items())[:1] + [("bundle/validation_predictions.csv", b"incorrect\n"[:10])]
        registry = self.make_archive(entries)
        with self.assertRaisesRegex(ValueError, "artifact_fingerprint_mismatch"):
            self.stage_archive(registry)
        self.assertFalse(staging.destination(self.root, self.item).exists())
        target = staging.destination(self.root, self.item)
        self.assertTrue(target.parent.is_dir())
        self.assertEqual(list(target.parent.iterdir()), [])

    def test_duplicate_members(self):
        entries = list(self.contents.items())
        registry = self.make_archive(entries + entries[:1])
        with self.assertRaisesRegex(ValueError, "duplicate_archive_entry"):
            self.stage_archive(registry)

    def test_unsafe_paths(self):
        for path in ("../unsafe", "C:/unsafe", "bundle\\other", "unexpected/file"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.stage_archive(self.make_archive([*self.contents.items(), (path, b"x")]))
        with self.assertRaisesRegex(ValueError, "repository_path_forbidden"):
            staging.external(staging.ROOT / "artifacts")
        pin, *other = self.item.files
        invalid = replace(self.item, files=(replace(pin, destination="runtime/../../escape.json"), *other))
        with self.assertRaisesRegex(ValueError, "invalid_artifact_file_pin"):
            staging.stage(self.root, invalid, lambda _: io.BytesIO(b""))
        self.assertFalse(self.root.exists())

    def test_symlinks_and_special_files(self):
        for kind in (stat.S_IFLNK, stat.S_IFIFO, stat.S_IFCHR):
            member = zipfile.ZipInfo("backup_manifest.json")
            member.create_system = 3
            member.external_attr = (kind | 0o600) << 16
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "Unsupported archive member"):
                self.stage_archive(self.make_archive([*self.contents.items(), (member, b"x")]))
        member = zipfile.ZipInfo("backup_manifest.json")
        member.external_attr = 0x400
        with self.assertRaisesRegex(ValueError, "Unsupported archive member"):
            self.stage_archive(self.make_archive([*self.contents.items(), (member, b"x")]))

    def test_existing_destination_conflict(self):
        target = staging.destination(self.root, self.item)
        target.mkdir(parents=True)
        marker = target / "keep"
        marker.write_bytes(b"operator data")
        with self.assertRaisesRegex(ValueError, "existing_destination_conflict"):
            self.stage_archive(self.make_archive())
        self.assertEqual(marker.read_bytes(), b"operator data")

    def test_interruption_cleans_temporary_directory_and_lock(self):
        with self.assertRaises(KeyboardInterrupt):
            staging.stage(self.root, self.item, lambda _: (_ for _ in ()).throw(KeyboardInterrupt()))
        target = staging.destination(self.root, self.item)
        self.assertEqual(list(target.parent.iterdir()), [])

    def test_missing_pipeline_does_not_create_root(self):
        pipeline = Candidate("tfidf_lr_code", "tfidf_lr", "code", "fixture", "pipelines", "baselines",
                             (FilePin("tfidf_lr_code.joblib", "runtime/tfidf_lr_code.joblib", 3, "0" * 64),), ())
        registry = replace(self.registry, candidates=(pipeline,))
        output = io.StringIO()
        with patch.object(staging, "load_scientific_registry", return_value=registry), redirect_stdout(output):
            self.assertEqual(staging.main(["--root", str(self.root), "baseline", "--candidate", pipeline.candidate,
                                           "--source", str(self.base / pipeline.files[0].source)]), 2)
        self.assertEqual(json.loads(output.getvalue()), {"tfidf_lr_code": "missing"})
        self.assertFalse(self.root.exists())

    def test_calibrator_and_registry_pins(self):
        registry = load_scientific_registry()
        raw = pinned_blob("calibration")
        manifest = registry.development["validation_manifest_sha256"]
        staging.validate_calibrator(raw, manifest)
        self.assertEqual(len(registry.candidates), 10)
        profiles = registry.profiles()
        self.assertEqual(profiles["historical_prefix"]["precision"], "fp16_autocast")
        self.assertEqual(profiles["structural"]["precision"], "fp32")
        for invalid in ({"classes": [1, 0]}, {"scaler_scale": [1, 0]}, {"scaler_mean": [1]},
                        {"coefficients": [[1, "wrong"]]}, {"intercept": [1e999]},
                        {"feature_source_sha256": "0" * 64}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                staging.validate_calibrator(json.dumps({**json.loads(raw), **invalid}), manifest)


if __name__ == "__main__":
    unittest.main()
