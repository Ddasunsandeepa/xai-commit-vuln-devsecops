"""Safety boundary checks for the metadata-only reconciliation tool."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import stat
import unittest
from unittest.mock import patch
import zipfile

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/reconcile_scientific_artifacts.py"
spec = importlib.util.spec_from_file_location("scientific_reconciliation", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ReconciliationSafetyTests(unittest.TestCase):
    def test_re_import_and_bundle_pattern(self):
        self.assertEqual(module.re.__name__, "re")
        self.assertIsInstance(module.BUNDLE_PATTERN, module.re.Pattern)

    def test_original_archive_member_preflight_before_filesystem_access(self):
        for member in ("../private", "/private", "C:/private", "src/file.py",
                       "reports/codejit_codebert_v3/code/code/best_model/config.json",
                       "reports/codejit_graphcodebert_v3/code/code/best_model/model.safetensors"):
            candidate = {"candidate": "codebert_code", "original_archive_member": member, "bundle_files": []}
            with self.subTest(member=member), patch.object(module, "local_path", side_effect=AssertionError("no filesystem access")):
                with self.assertRaisesRegex(ValueError, "original archive member"):
                    module.validate_registry_paths({"candidates": [candidate]}, {"models": []}, {})

    def test_cross_candidate_bundle_and_baseline_filename_denied(self):
        prefix = "reports/codejit_codebert_v3/code/code/best_model/"
        candidate = {"candidate": "codebert_code", "original_archive_member": prefix + "model.safetensors",
                     "bundle_files": [{"relative_path": prefix.replace("/code/code/", "/message/message/") + "config.json", "sha256": "a" * 64}]}
        with self.assertRaisesRegex(ValueError, "bundle path"):
            module.validate_registry_paths({"candidates": [candidate]}, {"models": []}, {})
        for name in ("../../outside.joblib", "/outside", "tfidf_lr_code.joblib"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "baseline filename"):
                module.validate_registry_paths({"candidates": []}, {"models": [{"candidate": "tfidf_lr_message", "filename": name}]}, {})

    def test_conflicting_inventory_pins_rejected_without_partial_update(self):
        pins = {"src/train_codejit_codebert.py": "a" * 64}
        before = dict(pins)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            module.merge_pins(pins, [{"path": "src/new.py", "sha256": "b" * 64},
                                    {"path": "src/train_codejit_codebert.py", "sha256": "c" * 64}])
        self.assertEqual(pins, before)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            module.merge_pins({}, [{"path": "src/file.py", "sha256": value * 64} for value in ("a", "b")])
        module.merge_pins(pins, [{"path": "src/train_codejit_codebert.py", "sha256": "a" * 64}])
        self.assertEqual(pins, before)

    def test_registry_fingerprint_conflicts_with_inventory(self):
        prefix = "reports/codejit_codebert_v3/code/code/best_model/"
        candidate = {"candidate": "codebert_code", "original_archive_member": prefix + "model.safetensors",
                     "bundle_files": [{"relative_path": prefix + "config.json", "sha256": "a" * 64}]}
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            module.validate_registry_paths({"candidates": [candidate]}, {"models": []}, {prefix + "config.json": "b" * 64})

    def test_redirected_original_member_denied(self):
        member = "reports/codejit_codebert_v3/code/code/best_model/model.safetensors"
        with patch.object(Path, "is_symlink", return_value=True), self.assertRaisesRegex(ValueError, "Redirected"):
            module.local_path(member)

    def test_special_zip_members_rejected_before_member_open(self):
        name = "reports/codejit_codebert_v3/code/code/best_model/config.json"
        kinds = [stat.S_IFLNK, stat.S_IFIFO, stat.S_IFSOCK, stat.S_IFCHR, stat.S_IFBLK, stat.S_IFDIR]
        for kind in kinds:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "fixture.zip"
                info = zipfile.ZipInfo(name); info.create_system = 3; info.external_attr = (kind | 0o600) << 16
                with zipfile.ZipFile(path, "w") as archive:
                    archive.writestr(info, b"untrusted")
                expected = hashlib.sha256(path.read_bytes()).hexdigest()
                with patch.object(zipfile.ZipFile, "open", side_effect=AssertionError("member must not open")):
                    with self.assertRaisesRegex(ValueError, "Unsupported"):
                        module.archive_records(path, expected, [{"repository_path": name, "expected_sha256": "0" * 64}])

    def test_unselected_symbolic_link_also_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.zip"
            info = zipfile.ZipInfo("unused-link"); info.create_system = 3; info.external_attr = (stat.S_IFLNK | 0o777) << 16
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(info, b"target")
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                module.archive_records(path, expected, [])

    def test_windows_special_attributes_and_regular_zip_modes(self):
        for attr in (0x10, 0x40, 0x400):
            info = zipfile.ZipInfo("config.json"); info.external_attr = attr
            with self.subTest(attr=attr), self.assertRaises(ValueError):
                module.validate_zip_member(info)
        for mode in (0, 0o600, stat.S_IFREG | 0o600):
            info = zipfile.ZipInfo("config.json"); info.external_attr = mode << 16
            module.validate_zip_member(info)
        info = zipfile.ZipInfo("folder/"); info.external_attr = (stat.S_IFDIR | 0o755) << 16 | 0x10
        module.validate_zip_member(info, allow_directory=True)
        with self.assertRaises(ValueError):
            module.validate_zip_member(info)

    def test_reported_archive_identity_omits_parent_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.zip"; path.write_bytes(b"not a zip")
            report, _ = module.archive_records(path, "0" * 64, [])
            self.assertEqual(report["filename"], "fixture.zip")
            self.assertNotIn(folder, str(report))

    def test_independent_data_and_unknown_paths_denied_before_open(self):
        for name in (
            "reports/codejit_e12_independent_evaluation/execution/predictions.csv",
            "reports/codejit_e12_independent_evaluation/analysis/independent_metrics.csv",
            "reports/codejit_cohort_v1/cohort_manifest.csv",
            "data/test.csv", "platform/backend/.env", "../secret",
            "/absolute", "C:/private", "src/../data/test.csv", "src\\file.py",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                module.local_path(name)

    def test_development_bundle_allowlist_excludes_other_research_files(self):
        good = "reports/codejit_codebert_v3/message/message/validation_predictions.csv"
        self.assertTrue(module.allowed(good))
        self.assertFalse(module.allowed(good.replace("validation", "test")))
        self.assertFalse(module.allowed(good.replace("message/message", "message/code")))

    def test_archive_digest_mismatch_never_opens_zip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.zip"
            path.write_bytes(b"not a zip")
            with patch.object(module.zipfile, "ZipFile", side_effect=AssertionError("must not open")):
                report, copies = module.archive_records(path, "0" * 64, [])
            self.assertEqual(report["verification_status"], "mismatch")
            self.assertEqual(copies, {})

    def test_duplicate_member_is_not_accepted_or_extracted(self):
        name = "reports/codejit_codebert_v3/code/code/best_model/config.json"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.zip"
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(path, "w") as archive:
                    archive.writestr(name, b"{}"); archive.writestr(name, b"{}")
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            _, copies = module.archive_records(path, expected, [{"repository_path": name, "expected_sha256": "0" * 64}])
            self.assertEqual(copies[name]["verification_status"], "missing_or_duplicate")
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["fixture.zip"])

    def test_archive_member_mismatch_is_reported(self):
        name = "reports/codejit_codebert_v3/code/code/best_model/config.json"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(name, b"{}")
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            _, copies = module.archive_records(path, expected, [{"repository_path": name, "expected_sha256": "0" * 64}])
            self.assertEqual(copies[name]["verification_status"], "mismatch")

    def test_non_bundle_archive_target_is_denied(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("unrelated", "no")
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                module.archive_records(path, expected, [{"repository_path": "unrelated"}])


if __name__ == "__main__":
    unittest.main()
