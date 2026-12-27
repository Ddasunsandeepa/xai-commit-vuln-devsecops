# Phase 4B.3.3 candidate-aware verification

The v2 workflow supports the six authoritative E12 transformer identities. The host derives the mode and all four runtime pins from the authoritative registry. The runner checks scope, candidate, mode, manifest, runtime pins, source bytes and environment evidence against the independently approved policy fingerprint. The original H.2 runner and policy remain the verification record for the code-only pass.

## GraphCodeBERT combined reference approval

The private files are in the external `kaggle-t4-compatibility-v1/remaining-transformer-preparation/graphcodebert_combined/reference-v2` directory.

| File or review item | SHA-256 |
| --- | --- |
| `graphcodebert_combined-tokenizer_reference_only.zip` (17,930,926 bytes) | `53d812080341a55c01c61386f2a69c9e91cb6f0291cd645ea50a050e6c1e0bb2` |
| `candidate-private-package.manifest.json` | `ca469fbafcfa84463ae4547263b2dde2c9b78cfd270b7cd998815e8bd458aaa1` |
| `graphcodebert-combined-reference-controls.zip` | `12e687e0456bbb57837a43ee2d07a99db694f18d3563811c96b6fa7d0aedeba6` |
| `execution-policy.final-for-approval.json` | `cb304eae0db33b8d7e6b13862d39fd0e4bba44bf8ad35bdc7d8dcf168864a78f` |
| `semantic-review-evidence.json` | `e38ea66180b9ac673034feecbe88671c01e525a03d6aa30a2ec12edc7bedd2a1` |

Reference approval confirms reuse of the same 323 previously reviewed historical extraction rows with the combined candidate's own runtime and tokenizer pins. The reference policy covers the reviewed H.2 T4 UUID and its live environment recheck. The archive contains the tokenizer, tokenizer configuration, classifier configuration, canonical unlabeled inputs and pinned code. The classifier weights stay on the host. The reference stage calls the original historical token builder and historical padding path via the native worker's reference branch, independently of the platform batching implementation. It returns pre-padding IDs, padded IDs, masks and canonical identities in 81 batches. The receipt binds the policy, candidate, runtime environment and exact token reference.

The operator explicitly approved the reference policy above for `graphcodebert_combined` `e12-original-v1`, combined mode, on T4 UUID `GPU-0ed27c97-1469-a8cd-8443-b04e2a2df0aa` and reported that the live preflight passed. The separate `operator-approval.reference-v2.json` record has SHA-256 `29e6f06f078355a1b77ea8f67374c310dcc95111aca4015494618ffbd6c9c696`. The approved policy bytes are preserved.

Semantic review is a separate decision. Review the evidence against the combined checkpoint and native tokenizer, the original training sources, direct binary targets, positive softmax column 1 and threshold 0.5. The supplied `semantic.draft.json` has a null review reference. After operator review, save a separate reviewed copy with the actual review reference and obtain its exact SHA-256. The replay packager requires a reviewed semantic file as well as the separately approved reference policy, verified tokenizer-only archive and returned receipts.

## Reference cell after fingerprint approval

Use the reviewed private Kaggle notebook with Internet off. Place both private ZIP files in `/kaggle/working` or adjust their paths to the private attachment directory. For a `.zip.bin` transport, change only the path.

```python
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

working = Path("/kaggle/working")
archive = working / "graphcodebert_combined-tokenizer_reference_only.zip"
controls = working / "graphcodebert-combined-reference-controls.zip"
approved = "cb304eae0db33b8d7e6b13862d39fd0e4bba44bf8ad35bdc7d8dcf168864a78f"
base = working / "graphcodebert-combined-reference-controls"
output = working / "graphcodebert-combined-reference-v2"
policy_name = "execution-policy.final-for-approval.json"
runner = "kaggle_candidate_replay_v2.py"
shared = "kaggle_compatibility_replay.py"
probe = "kaggle_environment_probe.py"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

if sha(controls.read_bytes()) != "12e687e0456bbb57837a43ee2d07a99db694f18d3563811c96b6fa7d0aedeba6":
    raise ValueError("Controls ZIP fingerprint mismatch")
names = (policy_name, runner, shared, probe, "K1.json", "K2.json", "K3.json")
with ZipFile(controls) as zipped:
    if sorted(zipped.namelist()) != sorted(names):
        raise ValueError("Unexpected controls ZIP members")
    files = {name: zipped.read(name) for name in names}
if sha(files[policy_name]) != approved:
    raise ValueError("Reference policy fingerprint mismatch")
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

Return `index.json`, `environment.json`, `reference.json` and `reference-receipt.json` privately, along with the separately recorded index SHA-256. On failure preserve the failure receipt and private logs. A changed session requires fresh environment capture and reviewed policy bindings before proceeding.

## Verified combined reference and semantic decision

The trusted host verified the returned ZIP, its four original receipt files, the independently printed index and the complete reference binding. The receipts are preserved under the candidate's `reference-v2/verified-reference-results` directory. The host summary SHA-256 is `00841e8d1c61fcc129336607d215f525d07f1a23b789410ceedda757398d4ba8`. The reference covered 323 ordered development commits across 63 repositories in 81 batches, with a final batch of three. All unpadded token IDs were in the native vocabulary, lengths ranged from 210 to 256, and right-padding and attention masks matched exactly. The reference completed in 12.062677 seconds. The live environment receipt matches the successful H.2 code-only runtime receipt.

The authoritative registry at `2075d2b85d202d16be12375544f2853452f4ed43` binds `graphcodebert_combined` to `reports/codejit_graphcodebert_v3/combined/combined/best_model/model.safetensors` with SHA-256 `4bb45ad25818900fcbdc54ffad2f53db67e008e1ca6f1e9d1276ca93b814aff7`. The host rehashed that checkpoint, the original config and both tokenizer files. The checkpoint bytes were read for integrity verification only. The tokenizer-only transport contains no classifier weights.

| Original source at `d5026083bc4869c7cb9e1117de96c9f004252b8b` | Verified SHA-256 |
| --- | --- |
| `src/prepare_codejit_cohort.py` | `c479ac3564e415667db06a7eed355b390605c6647c17aaff94df949a0b4af5c4` |
| `src/run_codejit_large_baselines.py` | `d19c5a05b0927298c08d82c05ea7259bcd29a30996c8b4970bc0af72d7b4a3f7` |
| `src/train_codejit_graphcodebert.py` | `26101976ad76079d562f6dd66f5c073c25148a89bd6b97bcf58c0c5626a83910` |
| `src/train_codejit_codebert.py` | `ed48b8c4341f5c7dd43fdfe489995a6842e7a34f5cdadde0bd6e3a5b7c1d6b8e` |

The wrapper selects GraphCodeBERT and delegates to the shared trainer. The trainer passes the dataset's original integer targets `0` and `1` directly to two-class cross-entropy. The decision for operator review is to bind those targets to dataset research-negative and research-positive respectively for this exact checkpoint. Interpret FP32-softmax column 1 as the research-positive probability and classify at `score >= 0.5` for the authoritative development replay. The replay source with SHA-256 `95fb94d81a76622cb77e6a40903db4a68baa897eed1c506571c61820a0b192af` fixes that decision threshold. The training source also records exploratory validation-tuned thresholds, which have no role in this replay.

This decision concerns dataset-defined research labels. It establishes neither real-world vulnerability ground truth nor probability calibration. Platform preprocessing parity and numerical compatibility remain replay-stage checks. The semantic draft retains its null review reference and awaits explicit operator approval of the decision and evidence fingerprint above.

## Combined development replay package

The operator explicitly approved the semantic interpretation for the combined checkpoint. The original draft and evidence are preserved. The separate `operator-approval.semantic-v2.json` has SHA-256 `788a98303faded6c9458b3c16113a0ccf588fa30c72acfda577cc87980ab1b5f`. The reviewed payload `semantic.reviewed.json` has SHA-256 `fba6da7a8df75d94c6d102986c590f1ca46bae6ad175e08864279c7ffddf91c7`. Both are in `reference-v2`.

The external `replay-v2` directory contains these verified files. Replay execution requires separate approval.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `graphcodebert_combined-candidate_development_replay.zip` | 517,529,030 | `ef89cb185454691dd5e5a2fa9bc2a68fd3f64c7784f872559a3fa1fad5e20f35` |
| `candidate-private-package.manifest.json` | 3,389 | `546601f84b48647b18a5006621480850c49d0e125742307e643b33f00404cb0d` |
| `graphcodebert-combined-replay-controls.zip` | 109,710 | `d91586c0fabc922b583a878e056ac6ee3f4a2b00578388ac85705a4ba613fa5f` |
| `execution-policy.final-for-approval.json` | 1,833 | `ce3bc21282c88ea0e76a49c5d4b062ac03ab7faba33303081945ba12a3ad57f4` |

### Approved Kaggle replay cell

The operator approved this combined development replay only on T4 UUID `GPU-0ed27c97-1469-a8cd-8443-b04e2a2df0aa`. The separate `operator-approval.replay-v2.json` has SHA-256 `01410fa59c54d380eea377f4ef9ddb0d3ad7da19a0ad63dd886504a2223d9d11`.

In the reviewed private notebook with Internet off, attach both replay ZIPs privately and set their paths below. A `.zip.bin` filename only changes its path. The runner revalidates the selected T4 UUID and H.2 runtime before entering parity, strict checkpoint loading, batch-four resources, historical replay and platform replay.

```python
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

working = Path("/kaggle/working")
archive = Path("/kaggle/input/PRIVATE-DATASET/graphcodebert_combined-candidate_development_replay.zip")
controls = working / "graphcodebert-combined-replay-controls.zip"
approved = "ce3bc21282c88ea0e76a49c5d4b062ac03ab7faba33303081945ba12a3ad57f4"
expected = "ce3bc21282c88ea0e76a49c5d4b062ac03ab7faba33303081945ba12a3ad57f4"
base = working / "graphcodebert-combined-replay-controls"
output = working / "graphcodebert-combined-replay-v2"
policy_name = "execution-policy.final-for-approval.json"
runner = "kaggle_candidate_replay_v2.py"
shared = "kaggle_compatibility_replay.py"
probe = "kaggle_environment_probe.py"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

if approved != expected:
    raise ValueError("Explicit replay approval required")
if sha(controls.read_bytes()) != "d91586c0fabc922b583a878e056ac6ee3f4a2b00578388ac85705a4ba613fa5f":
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

Return `index.json`, `environment.json`, `parity.json`, `checkpoint.json`, `resources.json`, `historical.json` and `platform.json` privately, along with the separately recorded index SHA-256. If a gate fails, stop and preserve the available failure receipt and private logs.

### Combined trusted host comparison

```powershell
$ArtifactRoot = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'platform-runtime'
$Base = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'codejit-e12/platform-verification/kaggle-t4-compatibility-v1'
$Replay = Join-Path $Base 'remaining-transformer-preparation/graphcodebert_combined/replay-v2'
$Results = 'PATH_TO_PRIVATELY_TRANSFERRED_RECEIPTS'
$Index = 'INDEX_SHA256_PRINTED_BY_RUNNER'
python -B platform/backend/scripts/prepare_candidate_replay_v2.py compare `
  --root $ArtifactRoot --evidence (Join-Path $Base 'h2-reviewed-for-approval') `
  --archive (Join-Path $Replay 'graphcodebert_combined-candidate_development_replay.zip') `
  --policy (Join-Path $Replay 'execution-policy.final-for-approval.json') `
  --policy-sha256 ce3bc21282c88ea0e76a49c5d4b062ac03ab7faba33303081945ba12a3ad57f4 `
  --results $Results --index-sha256 $Index
```

## Reusable host workflow

Use `python -B platform/backend/scripts/prepare_candidate_replay_v2.py prepare-reference --help` for any of the six identities. The common input inventory must be the pinned, already reviewed historical extraction inventory. The host rebases its candidate/runtime binding into the candidate-specific reference policy. For `prepare-replay`, supply the reviewed semantic payload and fingerprint, approved reference policy and fingerprint, reference transport, returned reference directory and independently recorded reference index fingerprint in addition to the common preparation arguments. The host verifies all four original runtime files, the candidate's original frozen validation CSV and the complete tokenizer reference binding before materializing a replay archive. Issue a new approval for that exact replay policy before executing any model. The v2 runner accepts either scope but runs only the stages permitted by the supplied policy.

Use `python -B platform/backend/scripts/prepare_candidate_replay_v2.py compare --help` after replay. The host compares the historical and platform scores against one another and against the candidate-specific frozen validation CSV. The three comparisons retain the original numerical and classification gates. Continue sequentially with candidate-specific receipts and separate output directories. The model archive load, resource, parity and inference stages require their own replay approval. Production inference remains disabled.
