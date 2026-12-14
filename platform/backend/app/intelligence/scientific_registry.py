"""Operator-only authoritative metadata extension for the platform model registry."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess

from app.intelligence.recovery.verification import parse_json

ROOT = Path(__file__).resolve().parents[4]
REPORTS = "reports/"
PREPARATION = REPORTS + "codejit_e12_final_preparation/20261213T092746318016Z/"
FREEZE = "910d6ffc0245d8c29d1e3d393b1eb231d3142712"
PINNED = {
    "transformers": ("2075d2b85d202d16be12375544f2853452f4ed43",
                     REPORTS + "codejit_e12c_original_checkpoint_verification/20261213T084446409150Z/authoritative_checkpoint_registry.json",
                     "c008dc267a7fc9e3e90d3342b553e0f961061cb008c3d65bd29f84366d57f47d"),
    "baselines": ("823f161079579a67733cd90044b39ce948fc0169",
                  REPORTS + "codejit_e12c_matched_baselines/20261213T091123337599Z/baseline_registry.json",
                  "b1c6d8180d87e5b5ad8c7bf1ca7c1fa01fb42a2f160a89be91315e0913f47c0b"),
    "calibration": ("823f161079579a67733cd90044b39ce948fc0169",
                    REPORTS + "codejit_e12c_final_calibrator/20261213T085729933889Z/calibrator_parameters.json",
                    "c6486aa0b36b6b5f4eced1e11117e21f5613ea8fbfffbff797dd6c788643e28f"),
    "runtime": (FREEZE, PREPARATION + "runtime.json",
                "d6ed0cf90b3e3a1ea25fece94ae6115885e3d64d4a5057f6e09d04804e652fc3"),
    "development": (FREEZE, PREPARATION + "development_verification_protocol.json",
                    "e1d074a6f2123209f5b4eb96024eb87824346e286bffc671a6447db139d8b16b"),
}
MODES = ("message", "code", "combined")
RUNTIME_FILES = frozenset(("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"))
DEVELOPMENT_FILES = frozenset(("results.json", "validation_predictions.csv"))
FEATURES = ("clipped_score_logit", "log1p_actual_windows")


def pinned_blob(key):
    revision, path, expected = PINNED[key]
    raw = subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=ROOT)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Authoritative Git blob fingerprint mismatch: {key}")
    return raw


@dataclass(frozen=True)
class FilePin:
    source: str
    destination: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Candidate:
    candidate: str
    family: str
    input_mode: str
    version: str
    category: str
    authority: str
    files: tuple[FilePin, ...]
    profiles: tuple[str, ...]
    calibration_compatibility: str | None = None


@dataclass(frozen=True)
class ScientificRegistry:
    candidates: tuple[Candidate, ...]
    archive_sha256: str
    archive_bytes: int
    runtime: dict
    development: dict

    def find(self, candidate):
        for record in self.candidates:
            if record.candidate == candidate:
                return record
        raise ValueError("Unknown scientific artifact candidate")

    def profiles(self):
        common = {name: self.runtime[name] for name in ("torch", "transformers", "numpy", "pandas")}
        return {
            "historical_prefix": {
                "dependencies": common, "device": "CUDA Tesla T4", "precision": "fp16_autocast",
                "batch_size": 4, "max_sequence_tokens": 256, "patch_prefix_bytes": 32768,
                "message_token_budget": 64, "tokenization": "checkpoint-native RoBERTa; historical build_tokens",
                "required_unpinned_packages": ("safetensors", "tokenizers"),
                "tolerance": 0.0001,
            },
            "structural": {
                "dependencies": common, "device": "CUDA Tesla T4", "precision": "fp32",
                "batch_size": 4, "max_sequence_tokens": 256, "patch_prefix_bytes": None,
                "tokenization": "checkpoint-native RoBERTa; full patch and BOS/EOS windows",
                "window_tokens": 254, "stride": 222, "window_budget": 8, "aggregation": "max",
                "selection": ("contiguous", "uniform", "greedy", "seeded_random"),
                "tolerance": 0.0001,
                "tolerance_scope": "historical aggregate scores under preserved structural profile",
                "required_unpinned_packages": ("safetensors", "tokenizers"),
            },
            "conventional": {"dependencies": {name: self.runtime[name] for name in ("sklearn", "numpy")},
                             "required_unpinned_packages": ("joblib", "scipy"),
                             "tokenization": "fitted TF-IDF pipeline", "patch_prefix_bytes": 32768},
            "calibration": {"dependencies": {"sklearn_reference": self.runtime["sklearn"]},
                            "features": FEATURES, "compatible_profile": "structural_greedy8",
                            "threshold": 0.5},
        }


def load_scientific_registry():
    authoritative = parse_json(pinned_blob("transformers"))
    baseline = parse_json(pinned_blob("baselines"))
    runtime = parse_json(pinned_blob("runtime"))
    protocol = parse_json(pinned_blob("development"))
    candidates = []
    for item in authoritative["candidates"]:
        family, mode = item["family"], item["input_mode"]
        name = item["candidate"]
        if family not in ("codebert", "graphcodebert") or mode not in MODES or name != f"{family}_{mode}":
            raise ValueError("Invalid authoritative candidate")
        prefix = f"reports/codejit_{family}_v3/{mode}/{mode}/"
        members = {prefix + "best_model/" + name: f"runtime/{name}" for name in RUNTIME_FILES}
        members.update({prefix + name: f"development/{name}" for name in DEVELOPMENT_FILES})
        files = tuple(FilePin(row["relative_path"], members[row["relative_path"]], row["bytes"], row["sha256"])
                      for row in item["bundle_files"])
        if len(files) != len(members) or {file.source for file in files} != members.keys():
            raise ValueError("Incomplete authoritative bundle")
        structural = name == "graphcodebert_code"
        candidates.append(Candidate(name, family, mode, "e12-original-v1", "transformers", "transformers",
                                    files, ("historical_prefix", "structural") if structural else ("historical_prefix",),
                                    "structural_greedy8" if structural else None))
    for item in baseline["models"]:
        name = item["candidate"]
        mode = {f"tfidf_lr_{mode}": mode for mode in MODES}[name]
        filename = f"{name}.joblib"
        if item["filename"] != filename:
            raise ValueError("Invalid authoritative baseline")
        candidates.append(Candidate(name, "tfidf_lr", mode, "e12-matched-v1", "pipelines", "baselines",
                                    (FilePin(filename, f"runtime/{filename}", item["bytes"], item["sha256"]),),
                                    ("conventional",)))
    expected = {f"{family}_{mode}" for family in ("codebert", "graphcodebert", "tfidf_lr") for mode in MODES}
    if len(candidates) != len(expected) or {item.candidate for item in candidates} != expected:
        raise ValueError("Incomplete authoritative catalog")
    raw = pinned_blob("calibration")
    source = PINNED["calibration"]
    candidates.append(Candidate("window_aware", "logistic_calibration", "code", "e12-frozen-v1",
                                "calibration", "calibration",
                                (FilePin(source[1], "runtime/calibrator_parameters.json", len(raw), source[2]),),
                                ("calibration",), "structural_greedy8"))
    return ScientificRegistry(tuple(candidates), authoritative["source_archive_sha256"],
                              authoritative["source_archive_bytes"], runtime, protocol["development"])
