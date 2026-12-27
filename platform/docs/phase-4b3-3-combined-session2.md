# Combined replay on Kaggle session 2

The original combined reference was reverified against the original H.2 evidence, reference policy, receipt chain and canonical cohort. Its exact bytes match the existing replay archive. The new policy changes only the GPU, environment hashes and review reference. K2 is byte-identical. K1 changes both device UUIDs and selection. K3 changes the selected UUID alone.

## Approved session-2 replay

The operator approved this replay only on `GPU-ed999d09-49e4-306c-ae49-29a9622ccf0d`. The separate approval record has SHA-256 `95d10bf7ca75371b2d6062c90be617a1cc374a6c4d8312aa3700e2ee2767ef1a`.

Keep Internet off. Use the original private replay archive and the new session2 controls. Adjust paths for private attachments or .zip.bin. Paste the explicitly approved digest. The runner performs live preflight before parity, checkpoint, resources and both replay paths. Stop on any failure and preserve logs and receipts.

```python
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

working = Path("/kaggle/working")
archive = Path("/kaggle/input/PRIVATE-DATASET/graphcodebert_combined-candidate_development_replay.zip")
controls = working / "replay-controls.zip"
approved = "07b06392ffd0ce1d4f36987e35c561b175e897f74a914ff09f4cc4ebf59bd4a1"
expected = "07b06392ffd0ce1d4f36987e35c561b175e897f74a914ff09f4cc4ebf59bd4a1"
if approved != expected:
    raise ValueError("Explicit session-2 approval required")
base = working / "combined-session2-controls"
output = working / "combined-session2-results"
policy_name = "execution-policy.final-for-approval.json"
runner = "kaggle_candidate_replay_v2.py"
shared = "kaggle_compatibility_replay.py"
probe = "kaggle_environment_probe.py"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

if approved != expected:
    raise ValueError("Explicit replay approval required")
if sha(controls.read_bytes()) != "3706c4dd798554d08832a4698229ad526b66c786eb27a065063b5c4619da481d":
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
if not archive.is_file():
    raise FileNotFoundError(archive)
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

Return the seven JSON files and independently printed index digest. Use the existing host comparison command with the original archive, the session2 folder for both evidence and policy, and the newly approved digest.

## Verified session-2 result

The v2 host comparator verified all seven receipts, the approved GPU and runtime, the canonical identities and the complete receipt chain. All three comparisons matched exactly across 323 commits in 63 repositories. Maximum and mean absolute error were zero, with zero rows exceeding 0.0001 and zero disagreements at 0.5. This verifies development compatibility for `graphcodebert_combined` `e12-original-v1` on the reviewed session-2 T4 profile.

The original receipts and host comparison are in `replay-v2/session2/verified-results`. The verification summary SHA-256 is `0b9355b08ec3ad49f73bcd831f09a223f8c290a3f26f19fd8a0a12e289003c9c`. The results ZIP SHA-256 is `20649fe1568cbb52d1ae4c4aa90623a20488f53d0df50a6dd4f02cad55dff070`.

| Stage | Seconds | Peak allocated bytes | Peak reserved bytes | End free bytes |
| --- | ---: | ---: | ---: | ---: |
| Parity | 16.693 | 0 | 0 | 15,366,684,672 |
| Checkpoint | 15.324 | 499,891,712 | 555,745,280 | 14,810,939,392 |
| Resources | 15.747 | 735,749,632 | 746,586,112 | 14,590,738,432 |
| Historical | 20.736 | 736,012,800 | 746,586,112 | 15,314,255,872 |
| Platform | 19.203 | 736,011,776 | 746,586,112 | 14,590,738,432 |

All stages started with 15,366,684,672 free GPU bytes. The resource stage measured 14,810,939,392 free after loading. The batch-four 10-token and 256-token forwards took 0.475182 and 0.023373 seconds. Free memory was sampled. `RobertaTokenizer` matched all pre-padding IDs, padded IDs and masks across 81 batches including the final three rows. Checkpoint diagnostics were clean. Both scorers used `RobertaForSequenceClassification` in evaluation mode with FP32 parameters, CUDA FP16 autocast and FP32 softmax column 1. SDPA was configured. The receipts do not identify the selected kernel.

Reproduce the host comparison without rerunning inference from the repository root.

```powershell
$Root = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'platform-runtime'
$Replay = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'codejit-e12/platform-verification/kaggle-t4-compatibility-v1/remaining-transformer-preparation/graphcodebert_combined/replay-v2'
$Session = Join-Path $Replay 'session2'
python -B platform/backend/scripts/prepare_candidate_replay_v2.py compare `
  --root $Root --evidence $Session --archive (Join-Path $Replay 'graphcodebert_combined-candidate_development_replay.zip') `
  --policy (Join-Path $Session 'execution-policy.final-for-approval.json') `
  --policy-sha256 07b06392ffd0ce1d4f36987e35c561b175e897f74a914ff09f4cc4ebf59bd4a1 `
  --results (Join-Path $Session 'verified-results') --index-sha256 7141fe2bbbda26ab3ce638bc75051413362ebb04d287e756e3a026061fb86265
```

## Future session rotation

Keep the original reference environment with its original policy. Verify that chain and the immutable replay archive before rotation. Use the H.2 bootstrap only for a changed session. Run `python -B platform/backend/scripts/rotate_candidate_session.py --help` and supply the previous policy and matching evidence directory, the existing archive, fresh ZIP and independently recorded hashes, selected UUID and a new output directory. The command rejects changes to stable runtime or capability and checks the four members and index. Review the new policy and obtain explicit fingerprint approval. Use a new notebook output directory for every run. A stable-profile mismatch requires separate review.
