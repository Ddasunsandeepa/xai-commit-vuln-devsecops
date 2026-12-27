# GraphCodeBERT message-only session 3

The session-2 GPU assertion stopped execution before the replay runner started. The existing classifier archive, native reference, semantic review, session-2 policy and approval remain the original records. The three pending CodeBERT policies still target session 2.

## Model-free capture

Keep Internet off. Set `source` to the private directory containing the original H.2 tools ZIP or its byte-identical .zip.bin copy. Run once. The cell checks both GPU UUIDs and the driver, then runs the unchanged H.2 bootstrap. Only the bootstrap's output path is redirected. The bootstrap still launches isolated probe and capability subprocesses.

```python
import hashlib
import json
import runpy
import subprocess
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

source = Path("/kaggle/working")
working = Path("/kaggle/working")
session = working / "message-session3-environment"
bundle = session / "h2-environment-evidence-session3.zip"
selected = "GPU-3da59f8c-6c14-1e85-f77f-d1effbaae8b6"
devices = {selected, "GPU-55f4baf2-ae8a-b905-f1c2-346b3a436659"}
tools = [p for p in (source / "h2-environment-tools.zip", source / "h2-environment-tools.zip.bin")
         if p.is_file()]
if len(tools) != 1 or hashlib.sha256(tools[0].read_bytes()).hexdigest() != (
    "ef367833559a1ad5036fb2977923c970c1e56bafbd5cdcea671905d5d2cd63be"
):
    raise ValueError("H.2 tools fingerprint mismatch")
listing = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
    text=True, timeout=15,
)
rows = [[part.strip() for part in line.split(",")] for line in listing.splitlines()]
if len(rows) != 2 or {row[0] for row in rows} != devices or any(
    row[1] not in {"Tesla T4", "NVIDIA Tesla T4"} or row[2] != "580.178.04" for row in rows
):
    raise ValueError("Session-3 GPU inventory mismatch")
print(listing)
names = ("kaggle_h2_bootstrap.py", "kaggle_compatibility_replay.py", "kaggle_environment_probe.py")
with ZipFile(tools[0]) as zipped:
    if sorted(zipped.namelist()) != sorted(names) or zipped.testzip() is not None:
        raise ValueError("Unexpected tools inventory")
    session.mkdir()
    for name in names:
        with (session / name).open("xb") as stream:
            stream.write(zipped.read(name))
bootstrap = session / names[0]
if hashlib.sha256(bootstrap.read_bytes()).hexdigest() != (
    "685b5d82294ff5878b73da9af9b17c0c5d8c3ce1993190a75076f779dd90a0ec"
):
    raise ValueError("Bootstrap fingerprint mismatch")
main = runpy.run_path(str(bootstrap))["main"]
original = working / "h2-environment-evidence.zip"
def session_path(value):
    return bundle if Path(value) == original else Path(value)

with patch.dict(main.__globals__, {"Path": session_path, "input": lambda prompt: selected}):
    main()
with ZipFile(bundle) as zipped:
    index = json.loads(zipped.read("review-index.json"))
    if index["gpu_uuid"] != selected or set(index["files_sha256"]) != {"K1.json", "K2.json", "K3.json"}:
        raise ValueError("Session-3 evidence binding mismatch")
    for name, pin in index["files_sha256"].items():
        if hashlib.sha256(zipped.read(name)).hexdigest() != pin:
            raise ValueError(f"Evidence mismatch: {name}")
print(bundle)
print("Bundle SHA-256", hashlib.sha256(bundle.read_bytes()).hexdigest())
print(json.dumps(index["files_sha256"], indent=2))
```

Return only the new ZIP and the printed bundle and K1/K2/K3 digests. The host must verify the four members, index, selected UUID, stable environment and capability before using the rotation script. The session-2 evidence directory is the combined replay's `replay-v2/session2` directory. Use the message replay's original policy and archive with a new `replay-v2/session3` destination. The new replay policy requires separate explicit approval.

## Approved session-3 replay

The operator approved this message-only replay on the selected session-3 GPU. The separate approval record SHA-256 is `c8de44a3990bc03569c1cc82c6109b1efa65d3872b8808906141a2130b378815`.

The verified capture passed the existing rotation gate. Only GPU UUIDs and sampled free memory changed. The session-3 controls are in `replay-v2/session3/replay-controls.zip`. Use those controls and the original message replay archive in one private attachment directory. Either file may have the .zip.bin suffix. Keep Internet off. Set the attachment directory and paste the separately approved policy digest before running. The runner performs live revalidation. Stop on failure and preserve the private logs and receipts.

```python
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

working = Path("/kaggle/working")
source = Path("/kaggle/input/PRIVATE-DATASET")
def transport(name):
    paths = [p for p in (source / name, source / (name + ".bin")) if p.is_file()]
    if len(paths) != 1:
        raise ValueError(f"Expected one transport for {name}")
    return paths[0]

archive = transport("graphcodebert_message-candidate_development_replay.zip")
controls = transport("replay-controls.zip")
approved = "4c702e8d95018470343b5196a0c4b86ba99c29736cda18d54d53463caeeb8163"
expected = "4c702e8d95018470343b5196a0c4b86ba99c29736cda18d54d53463caeeb8163"
if approved != expected:
    raise ValueError("Explicit session-3 approval required")
base = working / "message-session3-controls"
output = working / "message-session3-results"
policy_name = "execution-policy.final-for-approval.json"
runner = "kaggle_candidate_replay_v2.py"
shared = "kaggle_compatibility_replay.py"
probe = "kaggle_environment_probe.py"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

if sha(controls.read_bytes()) != "b01b797e308b35ed462cc355d05dc4a8b01caa3500ad9c2ff9796656c6cbdc42":
    raise ValueError("Controls ZIP fingerprint mismatch")
names = (policy_name, runner, shared, probe, "K1.json", "K2.json", "K3.json")
with ZipFile(controls) as zipped:
    if sorted(zipped.namelist()) != sorted(names):
        raise ValueError("Unexpected controls ZIP members")
    files = {name: zipped.read(name) for name in names}
if sha(files[policy_name]) != approved:
    raise ValueError("Replay policy fingerprint mismatch")
policy = json.loads(files[policy_name])
if policy["gpu_uuid"] != "GPU-3da59f8c-6c14-1e85-f77f-d1effbaae8b6":
    raise ValueError("Unexpected session-3 GPU")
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
bundle = working / "graphcodebert-message-session3-replay-results.zip"
with ZipFile(bundle, "x") as zipped:
    for key in names:
        zipped.write(output / key, key)
print("Index SHA-256", sha((output / "index.json").read_bytes()))
print("Bundle SHA-256", sha(bundle.read_bytes()))
```

Return the exported ZIP and both printed hashes. For host comparison use the session-2 message command with both policy and evidence pointing to `replay-v2/session3`, the new policy digest and the original archive. The pending CodeBERT reference policies still require separate rebinding and review.

## Verified session-3 outcome

The host verified the seven original receipts, approved environment, canonical identities and receipt chain. The summary SHA-256 is `138b330bf9d2e324515d0ababced908a889b022861cb350f0107725643bd6568`. Both scorers reproduced all 323 frozen scores exactly across 63 repositories. Each comparison had zero signed and absolute differences, zero violations and zero class disagreements. The minimum threshold margin was 0.0015769600868225098.

The native reference and replay matched exactly across 81 batches including the final three rows. The reference retains 147 sequences above 64 content tokens and 10 at the 256-token limit. The checkpoint loaded cleanly. All stages started with 15,526,068,224 free GPU bytes.

| Stage | Seconds | Peak allocated bytes | Peak reserved bytes | End free bytes |
| --- | ---: | ---: | ---: | ---: |
| Parity | 14.176 | 0 | 0 | 15,526,068,224 |
| Checkpoint | 14.900 | 499,891,712 | 555,745,280 | 14,970,322,944 |
| Resources | 15.171 | 735,749,632 | 746,586,112 | 14,750,121,984 |
| Historical | 17.865 | 736,012,800 | 750,780,416 | 15,473,639,424 |
| Platform | 16.560 | 736,011,776 | 750,780,416 | 14,745,927,680 |

Reproduce the host comparison from the repository root without running inference.

```powershell
$Root = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'platform-runtime'
$Replay = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'codejit-e12/platform-verification/kaggle-t4-compatibility-v1/remaining-transformer-preparation/graphcodebert_message/replay-v2'
$Session = Join-Path $Replay 'session3'
python -B platform/backend/scripts/prepare_candidate_replay_v2.py compare `
  --root $Root --evidence $Session --archive (Join-Path $Replay 'graphcodebert_message-candidate_development_replay.zip') `
  --policy (Join-Path $Session 'execution-policy.final-for-approval.json') `
  --policy-sha256 4c702e8d95018470343b5196a0c4b86ba99c29736cda18d54d53463caeeb8163 `
  --results (Join-Path $Session 'verified-results') --index-sha256 fa0ee2a7804a84b4feb99fe812bed20366bcfcd3ea92857c694722be344175b3
```

## Session-3 reference queue

The original tokenizer-only archives and semantic evidence remain in each candidate's `reference-v2` directory. New unapproved policies and controls are in its `session3` subdirectory. The external `session3-reference-readiness.json` records all fingerprints. Use the original archive and session-3 controls only after separate approval. The runner requires successful live revalidation.

| Candidate | Reference policy SHA-256 | Controls SHA-256 |
| --- | --- | --- |
| codebert_code | `631edcb09a38027c9850faf62c449967f170453d2df59aa246bfca00e9926689` | `9b12d269350cfbd1e885896a86547fce92c5dfdfd4bdd4ac74aeeac0a5158dde` |
| codebert_combined | `5438d83dce225abc2201e8ac4c1182867b24a2f2d0544fdaba474868642f4ce9` | `0c8cf13ed13b0ce94f5988b59e54aaef983f20de9731921d599b4d62d310c29a` |
| codebert_message | `89eddff1e23eb750e63ad416fcceb187d107c35058ee8e152b7245992852bcd3` | `9a39946bae551991f257c3bc974d91fef236c4085e30588d678a755c585dfe5f` |
