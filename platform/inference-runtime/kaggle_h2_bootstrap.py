"""Capture fresh, model-free H.2 evidence in a private Kaggle notebook."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

SOURCE_PINS = {
    "kaggle_compatibility_replay.py": "cf2d6e447d379db022fa2bb10bc0f1dc1c44fb20a2f4d8fe09edf4cb7d41456e",
    "kaggle_environment_probe.py": "42dfe38d56dde456a6b57bde3ee9b3b4e7a6bf90ec7677185d0a0ae7f14ed95f",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def capture(script, env, *args):
    return subprocess.check_output(
        [sys.executable, "-I", "-B", str(script), *args], env=env, timeout=60,
    )


def main():
    tools = Path(__file__).resolve().parent
    runner = tools / "kaggle_compatibility_replay.py"
    probe = tools / "kaggle_environment_probe.py"
    for name, pin in SOURCE_PINS.items():
        if sha((tools / name).read_bytes()) != pin:
            raise ValueError(f"Source fingerprint mismatch: {name}")
    api = runpy.run_path(str(runner))
    bundle = Path("/kaggle/working/h2-environment-evidence.zip")
    if bundle.exists():
        raise FileExistsError(bundle)

    env = api["child_environment"]("")
    env.pop("CUDA_VISIBLE_DEVICES")
    listing = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
        env=env, text=True, timeout=15,
    )
    devices = [tuple(cell.strip() for cell in row.split(",")) for row in listing.splitlines()]
    if (len(devices) != 2 or len({row[0] for row in devices}) != 2 or any(
        name not in {"Tesla T4", "NVIDIA Tesla T4"} or driver != "580.178.04"
        for _, name, driver in devices
    )):
        raise ValueError("Expected two distinct Tesla T4 UUIDs with the reviewed driver")
    print(listing)
    uuid = input("Enter the Tesla T4 UUID you reviewed and selected: ").strip()
    if uuid not in {row[0] for row in devices}:
        raise ValueError("Selected UUID was not listed")

    k2 = capture(probe, env)
    observed = api["parse"](k2)
    if len(observed["devices"]) != 2 or any(
        row["name"] != "Tesla T4" or row["compute_capability"] != [7, 5]
        for row in observed["devices"]
    ):
        raise ValueError("Full probe did not observe two Tesla T4 devices")
    api["validate_imported_packages"](observed)
    if (not observed["python"].startswith("3.13.16 ")
        or observed["python_abi"] != "cpython-313-x86_64-linux-gnu"
        or (observed["torch"], observed["torch_cuda_build"], observed["cudnn_version"])
        != ("2.11.0+cu130", "13.0", 92700)):
        raise ValueError("Unexpected compatibility profile")
    k3 = capture(runner, {**env, "CUDA_VISIBLE_DEVICES": uuid}, "capability")
    if api["parse"](k3) != {
        "gpu_uuid": uuid, "name": "Tesla T4", "compute_capability": [7, 5],
        "torch": "2.11.0+cu130", "cuda_build": "13.0",
        "synthetic_cuda": {"torch.float32": "passed", "torch.float16": "passed",
                           "cuda_fp16_autocast": "passed"},
    }:
        raise ValueError("Runner-specific capability evidence mismatch")

    k1 = {"schema_version": 1, "evidence_chain": "4B.3.3-H.2", "visible_gpus": devices,
          "selected_gpu_uuid": uuid, "source_sha256": SOURCE_PINS}
    files = {"K1.json": encode(k1), "K2.json": k2, "K3.json": k3}
    index = {
        "schema_version": 1, "evidence_chain": "4B.3.3-H.2", "gpu_uuid": uuid,
        "source_sha256": SOURCE_PINS, "bootstrap_sha256": sha(Path(__file__).read_bytes()),
        "files_sha256": {name: sha(raw) for name, raw in files.items()},
    }
    files["review-index.json"] = encode(index)
    with ZipFile(bundle, "x", compression=ZIP_DEFLATED) as zipped:
        for name, raw in files.items():
            zipped.writestr(name, raw)
    print(json.dumps(index, indent=2))
    print("Imported NumPy:", observed["package_identities"]["numpy"]["imported"])
    print("NumPy distributions:", observed["package_identities"]["numpy"]["distributions"])
    print("Bundle SHA-256:", sha(bundle.read_bytes()))


if __name__ == "__main__":
    main()
