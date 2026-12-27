# Phase 4B.3.3-H.2 Kaggle environment evidence recovery

H1-A stopped with zero of three original JSON exports verified. The original package audit JSON was also unavailable. Temporary notebook storage may have been lost. H.2 records a fresh chain and preserves the H.1 policy, runbook, source pins and historical evidence fingerprints.

In the current private Kaggle notebook, turn Internet off, select T4 x2 and leave the model archive detached. Place the verified `h2-environment-tools.zip` at `/kaggle/working/h2-environment-tools.zip`. Run this cell and enter the UUID of the T4 you select.

```python
import hashlib
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

working = Path("/kaggle/working")
transport = working / "h2-environment-tools.zip"
expected = "ef367833559a1ad5036fb2977923c970c1e56bafbd5cdcea671905d5d2cd63be"
if hashlib.sha256(transport.read_bytes()).hexdigest() != expected:
    raise ValueError("H.2 tools ZIP fingerprint mismatch")

tools = working / "h2-tools"
names = ("kaggle_compatibility_replay.py", "kaggle_environment_probe.py", "kaggle_h2_bootstrap.py")
with ZipFile(transport) as zipped:
    if sorted(zipped.namelist()) != sorted(names):
        raise ValueError("Unexpected tools ZIP members")
    tools.mkdir()
    for name in names:
        with (tools / name).open("xb") as output:
            output.write(zipped.read(name))

answer = input  # The notebook owns the input prompt for the subprocess.
listing = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
    text=True, timeout=15,
)
print(listing)
gpu_uuid = answer("Enter the Tesla T4 UUID you reviewed and selected: ").strip()
result = subprocess.run(
    [sys.executable, "-I", "-B", str(tools / "kaggle_h2_bootstrap.py")],
    input=gpu_uuid + "\n", text=True, check=True,
)
```

Download `/kaggle/working/h2-environment-evidence.zip` privately and separately record its printed SHA-256. K1 records the fresh H.2 GPU inventory and selection, K2 preserves the full dual-GPU probe, and K3 preserves the single-GPU capability result. The index records the source, bootstrap and evidence fingerprints. K2 distinguishes imported versions and module paths from the full inventory of matching distributions. The bootstrap requires imported NumPy 2.1.3 and the other pinned runtime imports. K3 checks FP32, native FP16 and FP16 autocast with synthetic inputs.

Before preparing the separate unapproved H.2 policy, verify the ZIP digest, exact four members and original member digests. Review the source pins, GPU UUID and driver, imported package identities, backend configuration and capability results. Bind the original replay archive and manifest, the reviewed H.2 member hashes and selected GPU UUID to the policy. Obtain explicit operator approval of its exact final SHA-256 before model replay. The existing numerical, cohort and resource criteria still apply.

## Reviewed capture and approval checkpoint

The four returned members matched the independently reported ZIP and K1/K2/K3 fingerprints. The review index matched the selected Tesla T4 UUID `GPU-0ed27c97-1469-a8cd-8443-b04e2a2df0aa`, the runner and probe pins, and the H.2 bootstrap pin. The full probe recorded two SM 7.5 Tesla T4s on driver 580.178.04. The selected UUID passed FP32, native FP16 and FP16 autocast.

K2 recorded Python 3.13.16, Linux 6.18.67+, glibc 2.39, Torch 2.11.0+cu130, CUDA 13.0, cuDNN 92700, Transformers 5.20.2, Tokenizers 0.23.3, Safetensors 0.8.0, Hugging Face Hub 1.33.0, pandas 2.3.3, scikit-learn 1.6.1 and Triton 3.6.0. The pinned modules resolved under `/usr/local/lib/python3.13/dist-packages`, including NumPy 2.1.3 at `numpy/__init__.py`. NumPy 1.26.4 appeared as secondary distribution metadata under `/usr/lib/python3/dist-packages`.

The backend recorded highest FP32 matmul precision, matmul TF32 off, cuDNN TF32 on, FP16 reduced-precision reduction on, cuDNN benchmark and both deterministic flags off, FP16 as the CUDA autocast dtype, and all four SDPA backends enabled. These flags describe availability and configuration. Kernel dispatch and replay compatibility still require execution. The unchanged runner accepts the H.2 K1 provenance object, uses full K2 stable fields for runtime comparison and requires exact K3 capability equality. The host exercised those checks with simulated runtime subprocess outputs. The notebook will perform the live checks.

The operator explicitly approved the exact bytes of `execution-policy.h2.final-for-approval.json` at SHA-256 `e83cfe3e95c16a3158bb88115007fb09f6da2362b50c2ef90e983801af547e89` for this H.2 development replay on GPU UUID `GPU-0ed27c97-1469-a8cd-8443-b04e2a2df0aa`. The separate `operator-approval.h2.json` record has SHA-256 `e65d089d0f82fdc8b92d442c8cc6804f7dd8de4fdc984f547c8848c79b3bb220`. The original policy filename and bytes are preserved.

## Kaggle replay cell after explicit approval

In the reviewed private notebook, keep Internet off. Place `h2-private-replay-controls.zip` in `/kaggle/working` and attach the original private model ZIP separately. The selected GPU UUID and stable runtime must still match the reviewed session. Substitute only the private dataset attachment path.

```python
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

working = Path("/kaggle/working")
controls = working / "h2-private-replay-controls.zip"
archive = Path("/kaggle/input/PRIVATE-DATASET/graphcodebert-code-private-package.zip")
approved_sha = "e83cfe3e95c16a3158bb88115007fb09f6da2362b50c2ef90e983801af547e89"
policy_name = "execution-policy.h2.final-for-approval.json"
runner = "kaggle_compatibility_replay.py"
probe = "kaggle_environment_probe.py"
base = working / "h2-reviewed-controls"
output = working / "h2-private-replay-result"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

if sha(controls.read_bytes()) != "2c08644e75271a45fa5c0272fe89554167f7d97214dfc79fdcb99f4b7470d483":
    raise ValueError("Controls ZIP fingerprint mismatch")
with ZipFile(controls) as zipped:
    names = ("K1.json", "K2.json", "K3.json", "review-index.json", policy_name, runner, probe)
    if sorted(zipped.namelist()) != sorted(names):
        raise ValueError("Unexpected controls ZIP members")
    files = {name: zipped.read(name) for name in names}
if sha(files[policy_name]) != approved_sha:
    raise ValueError("Execution policy fingerprint mismatch")
policy = json.loads(files[policy_name])
pins = {runner: policy["orchestration_sha256"], probe: policy["environment_probe_sha256"],
        **policy["environment_sha256"]}
for name, digest in pins.items():
    if sha(files[name]) != digest:
        raise ValueError(f"Policy binding mismatch: {name}")
if not archive.is_file():
    raise FileNotFoundError(archive)
base.mkdir()
for name, raw in files.items():
    with (base / name).open("xb") as stream:
        stream.write(raw)
subprocess.run(
    [sys.executable, "-I", "-B", str(base / runner), "--archive", str(archive),
     "--policy", str(base / policy_name), "--policy-sha256", approved_sha,
     "--evidence", str(base), "--output", str(output)],
    check=True,
)
```

Privately transfer the successful output directory's `index.json`, `environment.json`, `parity.json`, `checkpoint.json`, `resources.json`, `historical.json` and `platform.json`. Record the printed index SHA-256 separately. On failure preserve available `failure.json` and private logs and stop.

## Trusted host comparison

```powershell
$ArtifactRoot = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'platform-runtime'
$Verification = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'codejit-e12/platform-verification'
$Package = Join-Path $Verification 'kaggle-t4-compatibility-v1'
$Evidence = Join-Path $Package 'h2-reviewed-for-approval'
$ReturnedReceipts = 'PATH_TO_PRIVATELY_TRANSFERRED_RECEIPTS'
$ReturnedIndexSha256 = 'INDEX_SHA256_PRINTED_BY_RUNNER'
python -B platform/backend/scripts/prepare_kaggle_replay.py compare `
  --root $ArtifactRoot --run-root (Join-Path $Verification 'graphcodebert-code-local-v20e0ntk') `
  --archive (Join-Path $Package 'graphcodebert-code-private-package.zip') `
  --policy (Join-Path $Evidence 'execution-policy.h2.final-for-approval.json') `
  --policy-sha256 e83cfe3e95c16a3158bb88115007fb09f6da2362b50c2ef90e983801af547e89 `
  --evidence $Evidence --results $ReturnedReceipts --index-sha256 $ReturnedIndexSha256
```

## Verified replay outcome

The trusted host comparison passed for `graphcodebert_code` `e12-original-v1` on the reviewed H.2 Kaggle T4 profile. Set `$ReturnedReceipts` in the command above to `Join-Path $Package 'h2-verified-replay-results'` and `$ReturnedIndexSha256` to `d7f4212fca6337f199cfe4c6491bc76e3bdf2d8c4f2caad615c64a04c4fc06ad` to reproduce the comparison. The returned ZIP SHA-256 is `8c99634a7d4e6960631a21eda5008dc955e8eebfb8a66c0f436844de661b5fa8`. All seven original receipt files are preserved with the separate host comparison and verification summary. The summary SHA-256 is `b04c2aeff48fc04b69a73a24ef7a571df50847f860b2e4829107ebb58c6b0bda`.

| Comparison | Commits | Repositories | Max absolute error | Mean absolute error | Rows over 0.0001 | Class disagreements at 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical Kaggle vs. platform Kaggle | 323 | 63 | 0 | 0 | 0 | 0 |
| Historical Kaggle vs. frozen development | 323 | 63 | 0 | 0 | 0 | 0 |
| Platform Kaggle vs. frozen development | 323 | 63 | 0 | 0 | 0 | 0 |

The live environment matched the reviewed K2 stable fields and K3 capability evidence, including the approved T4 UUID, driver 580.178.04, Torch 2.11.0+cu130 and Transformers 5.20.2. `RobertaTokenizer` passed exact token and attention-mask parity for 81 canonical batches, including the final batch of three. The original checkpoint passed strict loading with clean diagnostics. Both replay paths observed `RobertaForSequenceClassification` in evaluation mode with FP32 parameters and CUDA FP16 autocast. Both exported the same ordered prediction digest.

| Stage | Wall time (s) | Peak allocated GPU bytes | Peak reserved GPU bytes | End free GPU bytes |
| --- | ---: | ---: | ---: | ---: |
| Parity | 16.296 | 0 | 0 | 15,366,684,672 |
| Checkpoint | 14.985 | 499,891,712 | 555,745,280 | 14,810,939,392 |
| Resources | 15.502 | 735,749,632 | 746,586,112 | 14,590,738,432 |
| Historical replay | 20.130 | 736,012,800 | 746,586,112 | 15,314,255,872 |
| Platform replay | 18.657 | 736,011,776 | 746,586,112 | 14,590,738,432 |

Resource forwards used batches of four at lengths 6 and 256 and took 0.425374 s and 0.023241 s in that order. The resource stage measured 124,647,170 FP32 parameters and a peak process RSS of 1,481,188 KiB. Reported wall times are per-stage elapsed times, and free GPU memory consists of sampled readings. The first-forward receipt records SDPA as the configured attention implementation. Actual kernel dispatch was not traced.

This result establishes development compatibility for the reviewed candidate and Kaggle T4 runtime profile. The failed local replay remains preserved, and production inference remains disabled. The next candidate requires its own reviewed verification and execution approval.
