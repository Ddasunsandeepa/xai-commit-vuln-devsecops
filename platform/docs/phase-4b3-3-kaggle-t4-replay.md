# Phase 4B.3.3-H Kaggle T4 development compatibility replay

The verified private ZIP contains 20 payload files and the original manifest. The ZIP is 517,558,362 bytes with SHA-256 `a3777d40124ee813dfe292854897cf50e26103bb6cbe1c488a8fc5a03bbc60c1`. The payload is 517,551,214 bytes and the uncompressed total is 517,555,410 bytes. The original manifest SHA-256 is `ea70f44d3a5bd1c9e55c6e92c1facf9035ea649121bc212666bf7a1b74f2f6a9`. The external `archive-verification.json` lists every member, its length and its fingerprint. The archive contains the original Safetensors model and unlabeled development inputs. Keep the archive, logs and outputs private. Frozen development scores and actual labels stay on the host.

## Environment evidence

| Field | Registry-pinned historical environment or evidence | Operator-observed Kaggle profile |
| --- | --- | --- |
| OS and architecture | Linux 6.18.55+, x86-64, glibc 2.39, GCC 13.3.0 | Ubuntu 24.04.4 LTS, Linux 6.18.55+, x86-64, glibc 2.39, GCC 13.3.0 |
| Python | 3.13.15 | 3.13.16, cpython-313-x86_64-linux-gnu |
| GPU | Two T4s | Two Tesla T4s, SM 7.5, driver 580.178.04 |
| Torch and CUDA | 2.11.0+cu128, CUDA 12.8 | 2.11.0+cu130, CUDA 13.0, reported cuDNN 92700 |
| Transformers and Tokenizers | Transformers 5.16.1. Tokenizers unresolved for the authoritative run | Transformers 5.20.2, Tokenizers 0.23.3 |
| Safetensors | Unresolved for the authoritative run | 0.8.0 |
| NumPy and pandas | 2.1.3 and 2.3.3 | 2.1.3 and 2.3.3 |
| Other dependencies | Exact Hub, cuDNN, driver, Triton, wheel hashes and transitive native dependencies unresolved | scikit-learn 1.6.1 and Triton 3.6.0. Exact full package inventory awaits K2 JSON |

The earlier development snapshot recorded Tokenizers 0.23.1, Safetensors 0.8.0 and cuDNN deterministic enabled. Its equivalence to the authoritative session is unresolved. Observed Kaggle settings include highest FP32 matmul precision, TF32 disabled for matmul and enabled for cuDNN, FP16 reduced-precision reduction enabled, cuDNN deterministic and benchmark disabled, global deterministic algorithms disabled and CUDA autocast dtype FP16. All four SDPA backends were reported enabled. Actual kernel dispatch remains unknown. Free memory was 15,526,068,224 bytes per device at observation time and is sampled afresh at replay.

The preserved local diagnostic produced identical ordered scores across historical, platform and platform repeat on a GTX 1650 with Max-Q Design. The original local replay still failed the frozen comparison on 117 rows, with a maximum difference of 0.0006518959999084473 and zero classification disagreements. The local evidence does not establish why Kaggle and local scores differ. The new T4 session is a distinct compatibility profile. A pass would apply only to that profile.

## Notebook cells and approval

1. Keep the notebook and dataset private. Turn **Internet off** in Kaggle settings, select T4 x2, and use the existing packages. Kaggle notebook isolation differs from the verified offline Docker boundary. Verify the Internet setting in the notebook UI. Hugging Face offline flags and local-only loads bind the model loader.
2. Place the refreshed runner and probe under `/kaggle/working/h1-tools/` with their original filenames. Copy the three previous JSON files byte-for-byte under `/kaggle/working/h1-original/` using the filenames in `previous` below. Keep the private model archive detached. The comparison and operator capability JSON stay as supplemental evidence. The exact prior environment JSON becomes K1.
3. Run this single model-free cell. It verifies both scripts against host pins, lists the two GPU UUIDs and prompts for the T4 UUID you explicitly select. The full dual-GPU probe becomes K2. The selected-GPU runner capability output becomes K3. The probe records all matching distribution names, versions and locations alongside each actual import version and module path.

   ```python
   import hashlib
   import json
   import os
   import subprocess
   import sys
   from pathlib import Path
   from zipfile import ZIP_DEFLATED, ZipFile

   working = Path("/kaggle/working")
   runner = working / "h1-tools/kaggle_compatibility_replay.py"
   probe = runner.with_name("kaggle_environment_probe.py")
   original = working / "h1-original"
   evidence = working / "h1-environment-evidence"

   def sha(data):
       return hashlib.sha256(data).hexdigest()

   source_pins = {
       runner: "cf2d6e447d379db022fa2bb10bc0f1dc1c44fb20a2f4d8fe09edf4cb7d41456e",
       probe: "42dfe38d56dde456a6b57bde3ee9b3b4e7a6bf90ec7677185d0a0ae7f14ed95f",
   }
   for path, expected in source_pins.items():
       if sha(path.read_bytes()) != expected:
           raise ValueError(f"Source fingerprint mismatch: {path.name}")

   previous = {
       "environment.json": "98fed4d7ebf5c929290e1049b92fa1cda7ab1adf6d111d5ab7bbe66a61d1e5f3",
       "environment-comparison.json": "76cf5b4ed9950742e41ca4e2435777b1daaa842f202215b909c143c4234088c0",
       "notebook-capability.json": "a483754f5c084dca7e0d25035841d59a2e5f16814dfba4bd13dad47ddb374745",
   }
   originals = {}
   for name, expected in previous.items():
       raw = (original / name).read_bytes()
       if sha(raw) != expected or not isinstance(json.loads(raw), dict):
           raise ValueError(f"Original evidence mismatch: {name}")
       originals[name] = raw

   env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
          "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"}
   env.pop("CUDA_VISIBLE_DEVICES", None)
   listing = subprocess.check_output(
       ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
       env=env, text=True, timeout=15,
   )
   devices = [tuple(part.strip() for part in row.split(",")) for row in listing.splitlines()]
   if len(devices) != 2 or len({row[0] for row in devices}) != 2 or any(
       name not in {"Tesla T4", "NVIDIA Tesla T4"} or driver != "580.178.04"
       for _, name, driver in devices
   ):
       raise ValueError("Expected two distinct Tesla T4 UUIDs with the reviewed driver")
   print(listing)
   gpu_uuid = input("Enter the Tesla T4 UUID you reviewed and selected: ").strip()
   if gpu_uuid not in {row[0] for row in devices}:
       raise ValueError("Selected UUID was not listed")

   def capture(script, child_env, *args):
       return subprocess.check_output(
           [sys.executable, "-I", "-B", str(script), *args], env=child_env, timeout=60,
       )

   k2 = capture(probe, env)
   observed = json.loads(k2)
   if len(observed["devices"]) != 2 or any(
       row["name"] != "Tesla T4" or row["compute_capability"] != [7, 5]
       for row in observed["devices"]
   ):
       raise ValueError("Full probe did not observe two Tesla T4 devices")
   k3 = capture(runner, {**env, "CUDA_VISIBLE_DEVICES": gpu_uuid}, "capability")
   capability = json.loads(k3)
   if (capability["gpu_uuid"] != gpu_uuid or capability["name"] != "Tesla T4"
       or capability["compute_capability"] != [7, 5]
       or capability["synthetic_cuda"] != {
           "torch.float32": "passed", "torch.float16": "passed", "cuda_fp16_autocast": "passed",
       }):
       raise ValueError("Runner-specific capability check failed")

   files = {
       "K1.json": originals["environment.json"], "K2.json": k2, "K3.json": k3,
       "original/environment-comparison.json": originals["environment-comparison.json"],
       "original/notebook-capability.json": originals["notebook-capability.json"],
   }
   summary = {
       "gpu_uuid": gpu_uuid, "visible_gpus": devices,
       "source_sha256": {path.name: digest for path, digest in source_pins.items()},
       "files_sha256": {name: sha(raw) for name, raw in files.items()},
   }
   files["review-index.json"] = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode()
   bundle = working / "h1-environment-evidence.zip"
   if evidence.exists() or bundle.exists():
       raise FileExistsError("Preserve the existing capture and choose a new output name")
   evidence.mkdir()
   for name, raw in files.items():
       path = evidence / name
       path.parent.mkdir(exist_ok=True)
       with path.open("xb") as stream:
           stream.write(raw)
   with ZipFile(bundle, "x", compression=ZIP_DEFLATED) as zipped:
       for name, raw in files.items():
           zipped.writestr(name, raw)
   print(json.dumps(summary, indent=2))
   print("Imported NumPy:", observed["package_identities"]["numpy"]["imported"])
   print("NumPy distributions:", observed["package_identities"]["numpy"]["distributions"])
   print("Bundle SHA-256:", sha(bundle.read_bytes()))
   ```

4. Download only `/kaggle/working/h1-environment-evidence.zip` privately and separately record the displayed bundle SHA-256. If the separate operator package audit already ran, include its original bytes and SHA-256 as supplemental evidence. On the verification host, check the bundle digest before extracting to a new external review directory and rehash each member against `review-index.json`. Review both T4 UUIDs, the selected UUID, actual import paths and versions, distribution metadata, driver and backend flags. The policy still requires NumPy 2.1.3 as the **imported** version. If 1.26.4 actually imports, keep the evidence and pause policy finalization. Duplicate metadata is one possible explanation and remains unconfirmed until the audit is reviewed. Populate `environment_sha256`, `gpu_uuid` and `review_reference` in the H.1 draft using the verified files. Review the exact final policy SHA-256 and get explicit approval before attaching the private replay archive or running the model.
5. Execute the following cell once after approval. Set the archive path to the private dataset attachment. The application verifies the ZIP against its approved transport fingerprint and the original trusted manifest pin, checks every member, then starts fresh single-GPU subprocesses for token and mask parity, checkpoint loading, batch-four resources and both replay arms. It checks exact token and mask parity against the preserved native reference and across the actual forward calls. The historical function receives synthetic zero placeholders for its unused label column. The platform scorer receives unlabeled rows. The peak reserved ceiling is 3,145,728,000 bytes and the sampled free-memory floor is 524,288,000 bytes. Each stage subprocess has a 600-second timeout. Free memory is sampled and does not reflect a continuous minimum.

   ```python
   import hashlib

   approved_sha = "REPLACE-WITH-EXPLICITLY-APPROVED-POLICY-SHA256"
   policy = evidence / "execution-policy.approved.json"
   archive = Path("/kaggle/input/PRIVATE-DATASET/graphcodebert-code-private-package.zip")
   output = Path("/kaggle/working/private-replay-result")
   raw = policy.read_bytes()
   if hashlib.sha256(raw).hexdigest() != approved_sha:
       raise ValueError("approved policy fingerprint mismatch")
   import json
   pins = json.loads(raw)
   probe = runner.with_name("kaggle_environment_probe.py")
   for path, key in ((runner, "orchestration_sha256"), (probe, "environment_probe_sha256")):
       if hashlib.sha256(path.read_bytes()).hexdigest() != pins[key]:
           raise ValueError("approved source fingerprint mismatch")
   subprocess.run(
       [sys.executable, "-I", str(runner), "--archive", str(archive),
        "--policy", str(policy), "--policy-sha256", approved_sha,
        "--evidence", str(evidence), "--output", str(output)],
       check=True,
   )
   ```

6. Privately transfer `index.json`, `environment.json` and the five stage JSON receipts. Record the reported index SHA-256 through the operator review channel. Preserve any failure evidence privately and stop on failure. The index and receipts cross-bind the policy, reviewed environment, preceding receipt digests and reference digest. These are byte-integrity checks and receipt consistency checks within the trusted notebook workflow.

## Trusted host comparison

Run this on the verification host with the original archive, exact approved policy and K1/K2/K3, and a separate copy of the recorded export index digest.

```powershell
$ArtifactRoot = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'platform-runtime'
$VerificationRoot = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'codejit-e12/platform-verification'
$RunRoot = Join-Path $VerificationRoot 'graphcodebert-code-local-v20e0ntk'
$Package = Join-Path $VerificationRoot 'kaggle-t4-compatibility-v1/graphcodebert-code-private-package.zip'
python -B platform/backend/scripts/prepare_kaggle_replay.py compare `
  --root $ArtifactRoot --run-root $RunRoot --archive $Package `
  --policy $ApprovedPolicy --policy-sha256 $ApprovedPolicySha256 `
  --evidence $ReviewedEnvironmentEvidence --results $ReturnedReceipts `
  --index-sha256 $ReturnedIndexSha256
```

The host verifies the archive, all ordered identities, finite bounded scores, reference evidence and receipt chain before comparison. It reports historical versus platform, historical versus frozen, and platform versus frozen separately. Each comparison uses threshold 0.5, maximum absolute error at most 0.0001 and zero classification disagreements. The cohort is 323 commits across 63 repositories in 81 canonical batches, ending with a batch of three. The original 32,768-byte patch prefix, length 256, message budget 64, FP16 CUDA autocast and FP32 softmax column 1 stay in force.

Background-job contracts, model-routing interfaces with unavailable providers, tenant isolation, audit logging, dashboard unavailable states, CI/CD integration and Kubernetes manifests with disabled providers can proceed independently. Production inference stays disabled. Kaggle replay remains pending exact environment evidence, a reviewed fingerprint and execution.
