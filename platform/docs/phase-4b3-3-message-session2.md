# GraphCodeBERT message-only session-2 replay

The operator approved the checkpoint interpretation and package preparation. The separate semantic approval SHA-256 is `e39943c0f269353b5a11d4d8edb27edf41cfda6edac4f70630a20ae7e362e45d`. The reviewed semantic payload SHA-256 is `f9007534dfde5204563cf3d76f6053c142ed07326e07036e12f88bc7afb489a4`. The original draft and evidence remain in reference-v2.

## Approved session-2 replay

The operator approved this message-only development replay on `GPU-ed999d09-49e4-306c-ae49-29a9622ccf0d`. The separate approval record SHA-256 is `8cb81cd30eb0402932fdd035d7939f2706c607fdd43e2caabbaea3007572990f`.

Keep Internet off. Put both private .zip.bin files in the same private attachment directory. Change only the dataset path. The runner verifies the session-2 GPU and runtime before parity, checkpoint loading, resources and both inference paths. Stop on failure and retain the private logs and receipts.

```python
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

working = Path("/kaggle/working")
archive = Path("/kaggle/input/PRIVATE-DATASET/graphcodebert_message-candidate_development_replay.zip.bin")
controls = archive.with_name("graphcodebert-message-replay-controls.zip.bin")
approved = "0e934ffb00313cf9b8ba65b1114d20c7f328fb7ec3d486c7157c0e390738f698"
expected = "0e934ffb00313cf9b8ba65b1114d20c7f328fb7ec3d486c7157c0e390738f698"
if approved != expected:
    raise ValueError("Explicit session-2 approval required")
base = working / "message-session2-controls"
output = working / "message-session2-results"
policy_name = "execution-policy.final-for-approval.json"
runner = "kaggle_candidate_replay_v2.py"
shared = "kaggle_compatibility_replay.py"
probe = "kaggle_environment_probe.py"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

if sha(controls.read_bytes()) != "6919bd6c160d0215afa161c106e0f2ef58f49de62b7c07c85b0d4495166d8f76":
    raise ValueError("Controls ZIP fingerprint mismatch")
names = (policy_name, runner, shared, probe, "K1.json", "K2.json", "K3.json")
with ZipFile(controls) as zipped:
    if sorted(zipped.namelist()) != sorted(names):
        raise ValueError("Unexpected controls ZIP members")
    files = {name: zipped.read(name) for name in names}
if sha(files[policy_name]) != approved:
    raise ValueError("Replay policy fingerprint mismatch")
policy = json.loads(files[policy_name])
pins = {runner: policy["orchestration_sha256"], shared: policy["shared_runner_sha256"],
        probe: policy["environment_probe_sha256"], **policy["environment_sha256"]}
for name, pin in pins.items():
    if sha(files[name]) != pin:
        raise ValueError(f"Control fingerprint mismatch: {name}")
with archive.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != policy["archive_sha256"]:
        raise ValueError("Replay archive mismatch")
base.mkdir()
for name, raw in files.items():
    with (base / name).open("xb") as stream:
        stream.write(raw)
subprocess.run(
    [sys.executable, "-I", "-B", str(base / runner), "--archive", str(archive),
     "--policy", str(base / policy_name), "--policy-sha256", approved,
     "--evidence", str(base), "--output", str(output)],
    check=True,
)
```

## Export after success

```python
names = ("index.json", "environment.json", "parity.json", "checkpoint.json",
         "resources.json", "historical.json", "platform.json")
index = json.loads((output / "index.json").read_bytes())
if index["policy_sha256"] != approved or set(index["files"]) != set(names[1:]):
    raise ValueError("Receipt inventory mismatch")
for key, pin in index["files"].items():
    if sha((output / key).read_bytes()) != pin:
        raise ValueError(f"Receipt mismatch: {key}")
bundle = working / "graphcodebert-message-session2-replay-results.zip"
with ZipFile(bundle, "x") as zipped:
    for key in names:
        zipped.write(output / key, key)
print("Index SHA-256", sha((output / "index.json").read_bytes()))
print("Bundle SHA-256", sha(bundle.read_bytes()))
```

Transfer the ZIP privately and record both digests separately. Verify the ZIP and extract the seven files into a new directory. Set the two variables below to that directory and the independently printed index digest.

```powershell
$ReturnedReceipts = 'PATH_TO_VERIFIED_RECEIPTS'
$ReturnedIndexSha256 = 'PRINTED_INDEX_SHA256'
$Root = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'platform-runtime'
$Replay = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'codejit-e12/platform-verification/kaggle-t4-compatibility-v1/remaining-transformer-preparation/graphcodebert_message/replay-v2'
$Session = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'codejit-e12/platform-verification/kaggle-t4-compatibility-v1/remaining-transformer-preparation/graphcodebert_combined/replay-v2/session2'
python -B platform/backend/scripts/prepare_candidate_replay_v2.py compare `
  --root $Root --evidence $Session --archive (Join-Path $Replay 'graphcodebert_message-candidate_development_replay.zip') `
  --policy (Join-Path $Replay 'execution-policy.final-for-approval.json') `
  --policy-sha256 0e934ffb00313cf9b8ba65b1114d20c7f328fb7ec3d486c7157c0e390738f698 `
  --results $ReturnedReceipts --index-sha256 $ReturnedIndexSha256
```
