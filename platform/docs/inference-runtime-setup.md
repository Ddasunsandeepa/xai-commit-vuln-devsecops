# Isolated inference runtime proposal

Phase 4B.2 verified synthetic diagnostic execution in an existing network-denied Docker image. The environment proposals below record the Phase 4B.1 audit. For the observed image, package inventory and current operator commands, see the [Phase 4B.2 report](phase-4b2-offline-inference.md).

## Observed environment, 2026-12-10

Both the default Python and existing FastAPI virtual environment use Python 3.12.0. Neither contains PyTorch, Transformers, safetensors, tokenizers, NumPy or huggingface-hub. Optional bounded native probing reports the runtime unavailable; no model load was attempted.

`nvidia-smi` reports NVIDIA GeForce MX150, driver 582.67, 2,048 MiB. This establishes driver/device presence only, not CUDA toolkit availability, supported wheel architectures or successful CUDA execution. No PyTorch CUDA build is installed. CPU-first verification is required; optional CUDA verification needs a separately reviewed compatible build and memory budget. Do not assume 2 GiB supports the original training batch.

Historical configuration reports Transformers 5.16.1. The research Dockerfile specifies Python 3.10 and torch 2.14.1 with CUDA 12.6, while the research requirements specify Transformers 5.18.0. A complete original training-environment lock is unavailable. These are conflicting provenance clues, not proof of the actual original Kaggle environment. Do not install into or upgrade the FastAPI environment.

## Proposed pins, not installed

Candidate CPU verification environment: local Python 3.12.0, `torch==2.14.1` from the official CPU wheel index, `transformers==5.16.1` (saved config version), `safetensors==0.8.0`, `tokenizers==0.23.1`, `numpy==2.2.6` (research requirement). Non-torch proposed top-level pins are in `platform/inference-runtime/requirements.cpu.proposed.txt`. Torch must be obtained from its CPU index separately, not by resolving every package against that index.

PyTorch CPU installation reference: https://pytorch.org/get-started/previous-versions/ . Transformers package version: https://pypi.org/project/transformers/5.16.1/ . safetensors release: https://pypi.org/project/safetensors/ .

**These pins are a proposal, not a tested or complete environment lock.** Their resolver compatibility, Python/wheel availability on this machine and numerical compatibility have not been verified. The exact original safetensors/tokenizers/hub versions are unknown. huggingface-hub and all other transitives must be resolved, reviewed and pinned with hashes before native loading. Do not mistake a pip freeze from a different environment for model provenance.

No package installation, upgrade, model download or environment creation was performed in Phase 4B.1. The following commands are proposed operator actions for Phase 4B.2 only after dependency review/authorization:

```powershell
python -m venv platform/.inference-venv
platform/.inference-venv/Scripts/python.exe -m pip install --dry-run torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
platform/.inference-venv/Scripts/python.exe -m pip install --dry-run -r platform/inference-runtime/requirements.cpu.proposed.txt
```

Review the resolution, obtain a complete hash-pinned platform-specific lock and an approved wheel set, then install only into the isolated environment. Installation commands must be approved explicitly; none are executed by recovery tooling. Keep all runtime/download/cache artifacts ignored and separate from application dependencies. No torchvision, torchaudio, training framework or all-model preload is required for this text classifier.

After the isolated environment is deliberately prepared:

```powershell
platform/.inference-venv/Scripts/python.exe platform/backend/scripts/checkpoint_recovery.py environment --probe-torch
```

This checks package versions and optional torch/CUDA import in a bounded child process, not checkpoint loadability. Reports always retain compatibility/load/replay as unverified until those checks exist and pass.

## Future offline loading constraints

Use only the verified staging directory, fixed RoBERTa classification classes, safetensors and explicit `local_files_only=True`, `trust_remote_code=False`, `use_safetensors=True`, `ignore_mismatched_sizes=False`, no pickle fallback and no automatic downloads. Set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`; override historical tokenizer metadata defaults rather than allowing network behavior. Reject custom auto-map/config code. Prefer a network-denied worker process. Do not send code to external services.

CPU FP32, `eval()` and no-gradient execution are the initial load/replay target. Historical prediction used CUDA FP16 autocast with float32 softmax; CPU results may differ. A replay tolerance must be predeclared, not chosen after inspecting errors. No loading implementation is enabled in this phase.

Resource planning estimate only: a roughly 125M-parameter FP32 encoder is approximately 0.5 GB of parameters; budget several GiB of host RAM for loader/tokenizer/runtime overhead, disk space for the archive plus isolated copies/reports, one model at a time and batch size one initially. These are estimates, not measurements of a recovered file. The verifier itself streams weight bytes and parses only bounded metadata/headers.
