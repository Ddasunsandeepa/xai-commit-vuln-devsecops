"""Synthetic CUDA probe. It has no model or tokenizer loading paths."""
import importlib.metadata as metadata
import json
import platform


def probe(torch):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("single_cuda_device_required")
    device = "cuda:0"
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    torch.cuda.reset_peak_memory_stats(device)
    matrix = torch.full((256, 256), 0.25, dtype=torch.float32, device=device)
    fp32 = matrix @ matrix
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        fp16 = matrix @ matrix
    torch.cuda.synchronize(device)
    if (fp32.dtype != torch.float32 or fp16.dtype != torch.float16
        or not all(value.is_cuda and torch.isfinite(value).all().item()
                   and (value == 16).all().item() for value in (fp32, fp16))):
        raise ValueError("synthetic_cuda_result_mismatch")
    return {
        "device": torch.cuda.get_device_name(device),
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "cuda_build": torch.version.cuda, "python": platform.python_version(),
        "free_bytes": free, "total_bytes": total,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "fp32": True, "fp16_autocast": True,
        "packages": {name: metadata.version(name) for name in (
            "torch", "transformers", "tokenizers", "safetensors", "huggingface-hub", "numpy", "pandas"
        )},
        "installed_distribution_versions": sorted(
            [dist.metadata["Name"], dist.version] for dist in metadata.distributions()
        ),
    }


if __name__ == "__main__":
    import torch
    print(json.dumps(probe(torch), allow_nan=False))
