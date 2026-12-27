"""Paste into a Kaggle Python cell before attaching data. Requires installed PyTorch."""
import importlib
import importlib.metadata as metadata
import json
import os
import platform
import re
import subprocess
import sys
import sysconfig

import torch

PACKAGE_MODULES = {
    "torch": "torch", "transformers": "transformers", "tokenizers": "tokenizers",
    "safetensors": "safetensors", "huggingface-hub": "huggingface_hub",
    "numpy": "numpy", "pandas": "pandas", "scikit-learn": "sklearn", "triton": "triton",
}


def package_identities(distributions):
    matches = {name: [] for name in PACKAGE_MODULES}
    for dist in distributions:
        name = dist.metadata["Name"]
        normalized = re.sub(r"[-_.]+", "-", name).lower() if name else ""
        if normalized not in matches:
            continue
        metadata_files = sorted(str(dist.locate_file(path)) for path in dist.files or ()
                                if path.name in {"METADATA", "PKG-INFO"})
        matches[normalized].append({"name": name, "version": dist.version,
                                    "root": str(dist.locate_file("")), "metadata_files": metadata_files})
    identities = {}
    for name, module_name in PACKAGE_MODULES.items():
        imported = {"module": module_name}
        try:
            module = importlib.import_module(module_name)
            imported.update(version=getattr(module, "__version__", None), file=getattr(module, "__file__", None))
        except Exception as exc:
            imported["error_type"] = type(exc).__name__
        identities[name] = {"imported": imported,
                            "distributions": sorted(matches[name], key=lambda row: json.dumps(row, sort_keys=True))}
    return identities


def probe():
    try:
        os_release = platform.freedesktop_os_release()
    except OSError:
        os_release = {}
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        driver = {"exit_code": smi.returncode, "rows_mib": smi.stdout.strip().splitlines()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        driver = {"error": type(exc).__name__}
    distributions = list(metadata.distributions())
    packages = sorted((d.metadata["Name"], d.version) for d in distributions
                      if d.metadata["Name"])
    identities = package_identities(distributions)
    cuda_available = torch.cuda.is_available()
    devices = []
    for index in range(torch.cuda.device_count() if cuda_available else 0):
        free, total = torch.cuda.mem_get_info(index)
        devices.append({"index": index, "name": torch.cuda.get_device_name(index),
                        "compute_capability": torch.cuda.get_device_capability(index),
                        "free_bytes": free, "total_bytes": total})
    cuda = torch.backends.cuda
    flags = {}
    for name in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled"):
        query = getattr(cuda, name, None)
        flags[name] = query() if query else None
    return {
        "python": sys.version, "python_abi": sysconfig.get_config_var("SOABI"),
        "platform": platform.platform(), "os_release": os_release, "libc": platform.libc_ver(),
        "torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(), "torch_build_config": torch.__config__.show(),
        "cuda_available": cuda_available, "devices": devices, "driver": driver,
        "packages": packages,
        "package_identities": identities,
        "native_cuda_packages": [entry for entry in packages if entry[0].lower().startswith(("nvidia", "cuda", "triton"))],
        "backend": {**flags, "matmul_precision": torch.get_float32_matmul_precision(),
                    "matmul_allow_tf32": cuda.matmul.allow_tf32,
                    "fp16_reduced_precision_reduction": getattr(cuda.matmul, "allow_fp16_reduced_precision_reduction", None),
                    "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                    "cudnn_deterministic": torch.backends.cudnn.deterministic,
                    "cudnn_benchmark": torch.backends.cudnn.benchmark,
                    "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                    "autocast_cuda_enabled": torch.is_autocast_enabled("cuda"),
                    "autocast_cuda_dtype": str(torch.get_autocast_dtype("cuda")),
                    "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")},
    }


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2, allow_nan=False))
