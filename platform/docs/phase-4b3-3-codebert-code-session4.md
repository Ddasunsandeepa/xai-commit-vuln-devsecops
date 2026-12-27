# CodeBERT session-4 tokenizer references

## Verified message-only development replay

The trusted host verified the seven receipts and all three numerical comparisons. Each matched all 323 scores across 63 repositories exactly. All signed and absolute differences were zero. The minimum threshold margin was 0.000274658203125. The verification summary SHA-256 is `8dfd7e6eadabc7760e48cfc77f78a721ec089d3b432ca089ee4f5b35ed257a04` and the comparison SHA-256 is `d7e497d83ab744303b91781dc1a14ffa6ae4bc56d574e2c7a2a9c0fe551d899a`.

The message-only reference matched all pre-padding and padded IDs and masks across 81 batches ending with three rows. The checkpoint loaded cleanly. Both paths recorded RobertaTokenizer and RobertaForSequenceClassification, 124,647,170 FP32 parameters, evaluation mode, gradients disabled, CUDA FP16 autocast and FP32 softmax column 1. The first input shape was [4, 48]. Offline throughput was 18.11 and 19.85 commits per second for historical and platform respectively.

| Stage | Seconds | Peak allocated bytes | Peak reserved bytes | End free bytes |
|---|---:|---:|---:|---:|
| Parity | 13.105 | 0 | 0 | 15,526,068,224 |
| Checkpoint | 14.287 | 499,891,712 | 555,745,280 | 14,970,322,944 |
| Resources | 15.119 | 735,749,632 | 746,586,112 | 14,750,121,984 |
| Historical | 17.834 | 736,012,800 | 750,780,416 | 15,473,639,424 |
| Platform | 16.271 | 736,011,776 | 750,780,416 | 14,745,927,680 |

The receipts already exist in `replay-v2/session4/verified-results`. To reproduce the comparison, use the host command below starting at the comparator invocation after setting the path and digest variables. The receipt extraction step requires a fresh destination.

## Approved CodeBERT message-only development replay

The separate replay approval record SHA-256 is `dc530ab59ca5e8d6c68947ac0bcff870c75f129efd8b22a3b931b1998f05cd61`. The approval covers only the reviewed session-4 T4 and remains conditional on live revalidation.

The operator approved the checkpoint-specific interpretation. The semantic approval record SHA-256 is `387c565cc94e5e9e9230c217348d2bbf7b3c60bb7bc140205eac452ebfda026a`. The reviewed semantic payload SHA-256 is `30ad96b5c2eed02851189c6c4df530faf51269c57e815f105cfdd5615c779011`. The replay manifest SHA-256 is `19f2cc1bcf39954fa760c2afd6373d9e42ce6468f1b8b9f8cf28dc2cd4d75c03`.

Attach the two private replay transports and run the approved cell once. Keep Internet off. The runner revalidates the session-4 GPU and environment before checking parity and loading the classifier. If the GPU or stable environment changes, stop and obtain fresh evidence, review and a new policy. Preserve logs and receipts on any failure.

```python
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

working = Path("/kaggle/working")
def transport(name, digest, size):
    matches = []
    for path in Path("/kaggle/input").rglob(name + "*"):
        if path.name not in {name, name + ".bin"} or not path.is_file() or path.stat().st_size != size:
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                matches.append(path)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one verified attachment for {name}")
    return matches[0]

archive = transport("codebert_message-candidate_development_replay.zip", "bcd61c298496174056023920794475afe5f25ca6cb6735dd5b14eb3f645acb1c", 516921381)
controls = transport("codebert-message-session4-replay-controls.zip", "5a6e85dac0c81d9cb9ca4af9da949f753c7fdc97e78a786e86b9053f06722d53", 109697)
approved = "b30b96a7a75aa459b3eec5d1da5080de4322d88b9a3dba3d838d8ae2f5fd0ff8"
expected = "b30b96a7a75aa459b3eec5d1da5080de4322d88b9a3dba3d838d8ae2f5fd0ff8"
if approved != expected:
    raise ValueError("Explicit session-4 approval required")
base = working / "codebert-message-session4-replay-controls"
output = working / "codebert-message-session4-replay-results"
policy_name = "execution-policy.final-for-approval.json"
runner = "kaggle_candidate_replay_v2.py"
shared = "kaggle_compatibility_replay.py"
probe = "kaggle_environment_probe.py"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

if sha(controls.read_bytes()) != "5a6e85dac0c81d9cb9ca4af9da949f753c7fdc97e78a786e86b9053f06722d53":
    raise ValueError("Controls ZIP fingerprint mismatch")
names = (policy_name, runner, shared, probe, "K1.json", "K2.json", "K3.json")
with ZipFile(controls) as zipped:
    if sorted(zipped.namelist()) != sorted(names):
        raise ValueError("Unexpected controls ZIP members")
    files = {name: zipped.read(name) for name in names}
if sha(files[policy_name]) != approved:
    raise ValueError("Replay policy fingerprint mismatch")
policy = json.loads(files[policy_name])
if (policy["candidate"], policy["mode"], policy["scope"]) != ("codebert_message", "message", "candidate_development_replay"):
    raise ValueError("Unexpected replay scope")
if policy["gpu_uuid"] != "GPU-50fd6367-0156-1ad1-3f3f-11bd4b082f67":
    raise ValueError("Unexpected session-4 GPU")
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

### Export after success

```python
names = ("index.json", "environment.json", "parity.json", "checkpoint.json", "resources.json", "historical.json", "platform.json")
index = json.loads((output / "index.json").read_bytes())
if index["policy_sha256"] != approved or set(index["files"]) != set(names[1:]):
    raise ValueError("Receipt inventory mismatch")
for key, pin in index["files"].items():
    if sha((output / key).read_bytes()) != pin:
        raise ValueError(f"Receipt mismatch: {key}")
bundle = working / "codebert-message-session4-replay-results.zip"
with ZipFile(bundle, "x") as zipped:
    for key in names:
        zipped.write(output / key, key)
print("Index SHA-256", sha((output / "index.json").read_bytes()))
print("Bundle SHA-256", sha(bundle.read_bytes()))
```

### Trusted host verification

Download the seven-receipt ZIP privately to the message candidate's `replay-v2/session4` directory. From the repository root, enter the independently printed hashes below. The command checks the ZIP and index before preserving the receipts in a new directory. The comparator verifies the receipt chain and reports exact matches separately from tolerance compliance. Stop on any failure and preserve the evidence.

```powershell
$Candidate = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'codejit-e12/platform-verification/kaggle-t4-compatibility-v1/remaining-transformer-preparation/codebert_message'
$Replay = Join-Path $Candidate 'replay-v2/session4'
$Bundle = Join-Path $Replay 'codebert-message-session4-replay-results.zip'
$Results = Join-Path $Replay 'verified-results'
$BundleSha = '4441191eec3f44ca1a6cf04d77a1b4fe390d40298b703cee909360ec89838d51'
$IndexSha = '86aee866ff0e3543b556f638b6213f7e714b912f3590232e75e70dc9d2d33d78'
@'
import hashlib,sys
from pathlib import Path
from zipfile import ZipFile
bundle, output = map(Path, sys.argv[1:3])
if hashlib.sha256(bundle.read_bytes()).hexdigest() != sys.argv[3]:
    raise ValueError("Bundle fingerprint mismatch")
names = ("index.json", "environment.json", "parity.json", "checkpoint.json",
         "resources.json", "historical.json", "platform.json")
with ZipFile(bundle) as zipped:
    if sorted(zipped.namelist()) != sorted(names) or zipped.testzip() is not None:
        raise ValueError("Receipt ZIP mismatch")
    files = {key: zipped.read(key) for key in names}
if hashlib.sha256(files["index.json"]).hexdigest() != sys.argv[4]:
    raise ValueError("Index fingerprint mismatch")
output.mkdir()
for key, raw in files.items():
    with (output / key).open("xb") as stream:
        stream.write(raw)
'@ | python -B - $Bundle $Results $BundleSha $IndexSha
if ($LASTEXITCODE -ne 0) { throw 'Receipt verification failed' }
python -B platform/backend/scripts/prepare_candidate_replay_v2.py compare `
  --root (Join-Path $env:RESEARCH_ARTIFACT_ROOT 'platform-runtime') `
  --evidence (Join-Path $Candidate 'reference-v2/session4') `
  --archive (Join-Path $Replay 'codebert_message-candidate_development_replay.zip') `
  --policy (Join-Path $Replay 'execution-policy.final-for-approval.json') `
  --policy-sha256 b30b96a7a75aa459b3eec5d1da5080de4322d88b9a3dba3d838d8ae2f5fd0ff8 `
  --results $Results --index-sha256 $IndexSha
```

## Verified message-only reference

On 27 December 2026 the trusted host verified the four original receipts and the approved session-4 policy, environment, runtime and historical sources. The summary in `codebert_message/reference-v2/session4/verified-reference-results/host-reference-verification.json` has SHA-256 `58a63eb8939436b1424794a1931ade241f13e2355c7a0e913cf621852b0a6ec1`. It records the full unpadded length histogram and all 81 batch widths in order.

The host matched all 323 canonical identities across 63 repositories. All 80 batches of four and the final batch of three passed special-token, vocabulary, right-padding and mask checks. The host decoded the returned IDs using the pinned byte-level vocabulary and checked every message against the authoritative extraction. The pinned builder used only the message, with up to 254 content tokens. Of 323 messages, 313 were complete and 10 were strict byte prefixes. The strict prefixes occurred exactly at the 256-token cap, at one-based rows 10, 45, 97, 171, 173, 184, 187, 255, 264 and 318. The 147 messages exceeding 64 content tokens confirm that the combined-mode budget did not apply.

Unpadded lengths ranged from 4 to 256 with mean 74.79876160990712. Batch widths ranged from 17 to 256, with 10 at 256. The configuration specifies RobertaTokenizer with 50,265 vocabulary entries. Native BOS and CLS are 0, PAD 1, EOS and SEP 2, UNK 3 and MASK 50264. The receipt did not identify the instantiated class. The reference took 9.843603 seconds. The environment sampled 15,526,068,224 free GPU bytes out of 15,636,037,632. Peak memory was not recorded. The archive excluded classifier weights and the chain covered only reference generation.

The shared trainer directly uses integer dataset targets for two-class cross-entropy. The proposed checkpoint interpretation is class 0 research-negative, class 1 research-positive, FP32 softmax column 1 and classification at score >= 0.5. These labels do not establish real-world vulnerability ground truth or commit security. The score is not a calibrated real-world vulnerability probability. Separate semantic approval is required before packaging.

## Verified combined development replay

The v2 host comparator verified the seven original receipts and all three comparisons on the reviewed session-4 T4. All 323 canonical commits across 63 repositories matched exactly. The minimum threshold margin was 0.006393104791641235 on both sides of each comparison. The summary SHA-256 is `50d23f10c1d335b2192a9e615f9ae3fb197544c70bed8e014acba13feed34fe0` and comparison SHA-256 is `2d40101d8b8b5dc4ded754569a4c9d4a0657f0ffbd474838eb0eafe194d0fa81`.

The 81 batches including the final three rows matched all native token IDs and masks. The preserved reference has 146 rows with both segments truncated, 172 with only patch truncation and five with neither. The raw byte limit affected 44 patches. The 90-token message with 140 patch tokens and all 150 allocations of 64 message and 188 patch tokens matched.

| Stage | Seconds | Peak allocated bytes | Peak reserved bytes | End free bytes |
|---|---:|---:|---:|---:|
| Parity | 15.357 | 0 | 0 | 15,526,068,224 |
| Checkpoint | 14.418 | 499,891,712 | 555,745,280 | 14,970,322,944 |
| Resources | 15.191 | 735,749,632 | 746,586,112 | 14,750,121,984 |
| Historical | 20.203 | 736,012,800 | 746,586,112 | 15,473,639,424 |
| Platform | 18.565 | 736,011,776 | 746,586,112 | 14,750,121,984 |

The historical and platform stage throughput was 15.99 and 17.40 commits per second respectively. The resource probe measured 1,480,524 KiB peak RSS. The 10-token and 256-token batch-four forwards took 0.283854 and 0.023515 seconds. Free memory was sampled. The configured attention implementation was SDPA. Actual kernel dispatch was unobserved.

Reproduce the host comparison without inference from the repository root.

```powershell
$Root = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'platform-runtime'
$Candidate = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'codejit-e12/platform-verification/kaggle-t4-compatibility-v1/remaining-transformer-preparation/codebert_combined'
$Replay = Join-Path $Candidate 'replay-v2/session4'
python -B platform/backend/scripts/prepare_candidate_replay_v2.py compare `
  --root $Root --evidence (Join-Path $Candidate 'reference-v2/session4') `
  --archive (Join-Path $Replay 'codebert_combined-candidate_development_replay.zip') `
  --policy (Join-Path $Replay 'execution-policy.final-for-approval.json') `
  --policy-sha256 5e8a0235e2eda88aa7730190560dd5e050a354b88974699089d7023ac8d2f6d9 `
  --results (Join-Path $Replay 'verified-results') --index-sha256 f1c42f86d10d88f246e500c9c90e9aaaf06602ade12421f1aea559d6ad1a540a
```

## Approved CodeBERT message-only reference

The session-4 tokenizer-only approval record SHA-256 is `2f444783062a04ea89b4a04b456505a9778c3cc354d7b5b767c67975e60582c9`. Attach the two private reference transports and keep Internet off. The runner revalidates the session before generating the message-only reference with BOS, up to 254 message tokens and EOS. Stop on failure and preserve logs and receipts.

```python
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

working = Path("/kaggle/working")
def transport(name, digest, size):
    matches = []
    for path in Path("/kaggle/input").rglob(name + "*"):
        if path.name not in {name, name + ".bin"} or not path.is_file() or path.stat().st_size != size:
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                matches.append(path)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one verified attachment for {name}")
    return matches[0]

archive = transport("codebert_message-tokenizer_reference_only.zip", "0f5e4b822f54953645759b7c3f2589bdf1558beeb18cb042631702cd79f69c9d", 17930884)
controls = transport("codebert-message-session4-reference-controls.zip", "f8ba8a8cf7af386733a4fdcd738e95faf2cf22b8ae5b4b2a7b9ea9fed3c703af", 109632)
approved = "dc92f7fc0de9ffcdcb29d431d04b9d5370cf87823cce0faec8c2588236045d32"
expected = "dc92f7fc0de9ffcdcb29d431d04b9d5370cf87823cce0faec8c2588236045d32"
if approved != expected:
    raise ValueError("Explicit session-4 approval required")
base = working / "codebert-message-session4-reference-controls"
output = working / "codebert-message-session4-reference-results"
policy_name = "execution-policy.final-for-approval.json"
runner = "kaggle_candidate_replay_v2.py"
shared = "kaggle_compatibility_replay.py"
probe = "kaggle_environment_probe.py"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

if sha(controls.read_bytes()) != "f8ba8a8cf7af386733a4fdcd738e95faf2cf22b8ae5b4b2a7b9ea9fed3c703af":
    raise ValueError("Controls ZIP fingerprint mismatch")
names = (policy_name, runner, shared, probe, "K1.json", "K2.json", "K3.json")
with ZipFile(controls) as zipped:
    if sorted(zipped.namelist()) != sorted(names):
        raise ValueError("Unexpected controls ZIP members")
    files = {name: zipped.read(name) for name in names}
if sha(files[policy_name]) != approved:
    raise ValueError("Reference policy fingerprint mismatch")
policy = json.loads(files[policy_name])
if (policy["candidate"], policy["mode"], policy["scope"]) != ("codebert_message", "message", "tokenizer_reference_only"):
    raise ValueError("Unexpected reference scope")
if policy["gpu_uuid"] != "GPU-50fd6367-0156-1ad1-3f3f-11bd4b082f67":
    raise ValueError("Unexpected session-4 GPU")
pins = {runner: policy["orchestration_sha256"], shared: policy["shared_runner_sha256"],
        probe: policy["environment_probe_sha256"], **policy["environment_sha256"]}
for name, pin in pins.items():
    if sha(files[name]) != pin:
        raise ValueError(f"Control fingerprint mismatch: {name}")
with archive.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != policy["archive_sha256"]:
        raise ValueError("Reference archive mismatch")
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

### Export after success

```python
names = ("index.json", "environment.json", "reference.json", "reference-receipt.json")
index = json.loads((output / "index.json").read_bytes())
if index["policy_sha256"] != approved or set(index["files"]) != set(names[1:]):
    raise ValueError("Receipt inventory mismatch")
for key, pin in index["files"].items():
    if sha((output / key).read_bytes()) != pin:
        raise ValueError(f"Receipt mismatch: {key}")
bundle = working / "codebert-message-session4-reference-results.zip"
with ZipFile(bundle, "x") as zipped:
    for key in names:
        zipped.write(output / key, key)
print("Index SHA-256", sha((output / "index.json").read_bytes()))
print("Bundle SHA-256", sha(bundle.read_bytes()))
```

Return the four-receipt ZIP and both printed hashes privately.

## Verified combined reference

On 27 December 2026 the host verified the original four receipts, approved session-4 bindings and 323 ordered development inputs across 63 repositories. The summary under `codebert_combined/reference-v2/session4/verified-reference-results/host-reference-verification.json` has SHA-256 `6c9ce5dc7801d1379131e5be1e4c9327f0c16f6d704e85502642d9ab4d6e20c3`. All 81 batches padded to 256, with three rows in the last batch. The host checked native special tokens, vocabulary bounds, right-padding and masks.

The byte-level vocabulary decoded every segment to the original text or a strict prefix. The host checked the pinned builder's allocation using those token prefixes and one additional token for each segment with omitted bytes. This verifies the allocation and content without a second native tokenizer run. Of 323 messages, 146 were truncated. Of 323 selected patches, 318 were truncated at the token stage. Separately, 44 raw patches exceeded 32,768 bytes. One complete 140-token patch allowed the message to expand to 90 tokens. The five shorter sequences had lengths 210, 232, 234, 235 and 249. The remaining 318 reached 256.

The reference took 11.963974 seconds. The environment sampled 15,526,068,224 free GPU bytes out of 15,636,037,632. The configuration specifies RobertaTokenizer. The receipt provides neither the instantiated class nor peak memory. The archive excluded classifier weights and the chain covers only reference generation.

The shared CodeBERT trainer uses original integer targets in two-class cross-entropy. The proposed interpretation for this checkpoint is class 0 research-negative, class 1 research-positive, FP32 softmax column 1 and classification at score >= 0.5. These labels do not establish real-world vulnerability ground truth, calibrated probability or commit security. Semantic promotion awaits explicit approval.

## Verified code-only reference — 26 December 2026

The host verified the returned ZIP, original receipts, index and session-4 bindings. The summary in `reference-v2/session4/verified-reference-results/host-reference-verification.json` has SHA-256 `a3577eabadaa532ebeda2f4357085956e329007011f66e739f265857b8f006ff`. The tokenizer-only archive excluded classifier weights and the reference stage produced no probability outputs.

All 323 commits across 63 repositories matched canonical order. The 81 dynamic batches all padded to 256, including the final three rows. The native vocabulary has 50,265 IDs. The tokenizer configuration specifies RobertaTokenizer, with BOS and CLS 0, PAD 1, EOS and SEP 2, UNK 3 and MASK 50264. The receipt does not report the instantiated class. All token ranges, special boundaries, right-padding and masks passed.

The 310 sequences at length 256 decoded to strict prefixes of their selected patch text. The other 13 matched the complete selected bytes and each had a distinct length of 142, 184, 200, 201, 207, 213, 224, 225, 236, 242, 244, 246 or 251. The historical builder encodes only patch text. The host checked the first 32,768 raw bytes with UTF-8 replacement decoding. Forty-four patches exceeded that byte limit. The stage took 12.958499 seconds. The environment sampled 15,526,068,224 free GPU bytes out of 15,636,037,632. The reference receipt contains no peak memory measurements.

The pending semantic review binds the original CodeBERT code-only checkpoint to the shared trainer and direct binary dataset targets. The proposed interpretation is class 0 research-negative, class 1 research-positive, FP32 softmax column 1 and classification at score >= 0.5. These dataset labels do not establish real-world vulnerability ground truth or score calibration. Separate operator approval is required before semantic promotion and packaging.

The reviewed session-4 capture matched the independent notebook hashes. K2 is byte-identical to session 3. K1 and K3 changed only in GPU identity. Each reference archive remains in its candidate's reference-v2 directory. The new controls and policies are in reference-v2/session4.

| Candidate | Archive bytes | Archive SHA-256 | Controls bytes | Controls SHA-256 | Policy SHA-256 |
|---|---:|---|---:|---|---|
| codebert_code | 17930875 | 7cf9d5d4bba41659e89e757a369d90adf9d861e292986ccf3d22246238cd4e67 | 109623 | d8edda3ee19e5d34e056a8b48e02ebf4c4002d0f8571dbd119e8d4c8b68a2320 | 0364e0de88f3771df4d84fe720c250f5fd9b10fda5fd23da0d271c4ef4be75cd |
| codebert_combined | 17930887 | 896717bceafbe5a41163a6079310ae73be3fe3eebcf322b1961d1bb77e5721ef | 109635 | 283f03a709e1849de2ce364d5d43a8bd47b59b68cd0fd53a911edea565b63dee | 365eca663d1251c0bd1843475402359f7e8155d268936f0846ee31a67dbfe0cf |
| codebert_message | 17930884 | 0f5e4b822f54953645759b7c3f2589bdf1558beeb18cb042631702cd79f69c9d | 109632 | f8ba8a8cf7af386733a4fdcd738e95faf2cf22b8ae5b4b2a7b9ea9fed3c703af | dc92f7fc0de9ffcdcb29d431d04b9d5370cf87823cce0faec8c2588236045d32 |

## Approved CodeBERT code-only reference

The operator approved only the session-4 `codebert_code` tokenizer reference. The separate approval record SHA-256 is `c27ecc4323c18376e34e45c53730ae687b978d791e2452b34f42b8aacea9ab80`. Combined and message references remain unapproved.

Keep Internet off. Attach the original reference ZIP and the named session-4 controls privately. The cell discovers the matching ZIP or ZIP.BIN by filename, size and fingerprint. Run it once with the approved digest below. The runner revalidates the live environment before generating the reference. Stop and preserve logs on failure.

```python
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

working = Path("/kaggle/working")
def transport(name, digest, size):
    matches = []
    for path in Path("/kaggle/input").rglob(name + "*"):
        if path.name not in {name, name + ".bin"} or not path.is_file() or path.stat().st_size != size:
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                matches.append(path)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one verified attachment for {name}")
    return matches[0]

archive = transport("codebert_code-tokenizer_reference_only.zip", "7cf9d5d4bba41659e89e757a369d90adf9d861e292986ccf3d22246238cd4e67", 17930875)
controls = transport("codebert-code-session4-reference-controls.zip", "d8edda3ee19e5d34e056a8b48e02ebf4c4002d0f8571dbd119e8d4c8b68a2320", 109623)
approved = "0364e0de88f3771df4d84fe720c250f5fd9b10fda5fd23da0d271c4ef4be75cd"
expected = "0364e0de88f3771df4d84fe720c250f5fd9b10fda5fd23da0d271c4ef4be75cd"
if approved != expected:
    raise ValueError("Explicit session-4 approval required")
base = working / "codebert-code-session4-reference-controls"
output = working / "codebert-code-session4-reference-results"
policy_name = "execution-policy.final-for-approval.json"
runner = "kaggle_candidate_replay_v2.py"
shared = "kaggle_compatibility_replay.py"
probe = "kaggle_environment_probe.py"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

if sha(controls.read_bytes()) != "d8edda3ee19e5d34e056a8b48e02ebf4c4002d0f8571dbd119e8d4c8b68a2320":
    raise ValueError("Controls ZIP fingerprint mismatch")
names = (policy_name, runner, shared, probe, "K1.json", "K2.json", "K3.json")
with ZipFile(controls) as zipped:
    if sorted(zipped.namelist()) != sorted(names):
        raise ValueError("Unexpected controls ZIP members")
    files = {name: zipped.read(name) for name in names}
if sha(files[policy_name]) != approved:
    raise ValueError("Reference policy fingerprint mismatch")
policy = json.loads(files[policy_name])
if (policy["candidate"], policy["mode"], policy["scope"]) != ("codebert_code", "code", "tokenizer_reference_only"):
    raise ValueError("Unexpected reference scope")
if policy["gpu_uuid"] != "GPU-50fd6367-0156-1ad1-3f3f-11bd4b082f67":
    raise ValueError("Unexpected session-4 GPU")
pins = {runner: policy["orchestration_sha256"], shared: policy["shared_runner_sha256"],
        probe: policy["environment_probe_sha256"], **policy["environment_sha256"]}
for name, pin in pins.items():
    if sha(files[name]) != pin:
        raise ValueError(f"Control fingerprint mismatch: {name}")
with archive.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != policy["archive_sha256"]:
        raise ValueError("Reference archive mismatch")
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
names = ("index.json", "environment.json", "reference.json", "reference-receipt.json")
index = json.loads((output / "index.json").read_bytes())
if index["policy_sha256"] != approved or set(index["files"]) != set(names[1:]):
    raise ValueError("Receipt inventory mismatch")
for key, pin in index["files"].items():
    if sha((output / key).read_bytes()) != pin:
        raise ValueError(f"Receipt mismatch: {key}")
bundle = working / "codebert-code-session4-reference-results.zip"
with ZipFile(bundle, "x") as zipped:
    for key in names:
        zipped.write(output / key, key)
print("Index SHA-256", sha((output / "index.json").read_bytes()))
print("Bundle SHA-256", sha(bundle.read_bytes()))
```

Return the ZIP privately with both printed SHA-256s. The host will verify the 323 canonical commits, 63 repositories, 81 batches, final batch of three, native IDs and masks. Semantic review and classifier replay require separate decisions.

## Approved CodeBERT combined development replay

The operator approved only the combined development replay on session-4 GPU `GPU-50fd6367-0156-1ad1-3f3f-11bd4b082f67`, subject to live revalidation. The separate replay approval record SHA-256 is `420eef040afff1d379ea8ca59af2d2689810902cb4e7a4c79dd3a2832a4e3c81`.

The operator approved the checkpoint-specific semantics. The separate approval record SHA-256 is `ba1112de56cd7f24036f5c9ed45623e0255a2d66da13921e1123da68c584f376`. The reviewed semantic payload SHA-256 is `1029ec67caca5aaeb20203f914a7ac9ffb1794d6192f0aac89c5513bdd9b1668`. The full manifest SHA-256 is `fc9e6e4a62cf5b1fd9333b6be3012a3edfa148685a1c3c561f9d2576f2850091`.

The reference retained 146 rows with both segments truncated, 172 with only patch truncation and five with neither. The separate raw byte limit affected 44 patches. The 64-message and 188-patch allocation occurred 150 times. All 81 batches padded to 256. The complete 90-token message and 140-token patch illustrate the historical redistribution rule.

Attach the two private replay transports and run the cell once with the approved digest below. Keep Internet off. The cell discovers exact filenames, lengths and hashes. Live revalidation precedes parity and checkpoint loading. The runner records the actual tokenizer class and sampled resources. Stop on failure and preserve logs. Return the seven-receipt ZIP and both printed hashes privately.

```python
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

working = Path("/kaggle/working")
def transport(name, digest, size):
    matches = []
    for path in Path("/kaggle/input").rglob(name + "*"):
        if path.name not in {name, name + ".bin"} or not path.is_file() or path.stat().st_size != size:
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                matches.append(path)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one verified attachment for {name}")
    return matches[0]

archive = transport("codebert_combined-candidate_development_replay.zip", "51c5b58cc03c3059b374dbf7205788207e8ab66ef3a6f194d8c03a3bcd24449a", 517528981)
controls = transport("codebert-combined-session4-replay-controls.zip", "ce1d316d515cad7a4db82ac5dcc15c0de21f5d1fd5cdf571cc175cd9af8e033f", 109700)
approved = "5e8a0235e2eda88aa7730190560dd5e050a354b88974699089d7023ac8d2f6d9"
expected = "5e8a0235e2eda88aa7730190560dd5e050a354b88974699089d7023ac8d2f6d9"
if approved != expected:
    raise ValueError("Explicit session-4 approval required")
base = working / "codebert-combined-session4-replay-controls"
output = working / "codebert-combined-session4-replay-results"
policy_name = "execution-policy.final-for-approval.json"
runner = "kaggle_candidate_replay_v2.py"
shared = "kaggle_compatibility_replay.py"
probe = "kaggle_environment_probe.py"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

if sha(controls.read_bytes()) != "ce1d316d515cad7a4db82ac5dcc15c0de21f5d1fd5cdf571cc175cd9af8e033f":
    raise ValueError("Controls ZIP fingerprint mismatch")
names = (policy_name, runner, shared, probe, "K1.json", "K2.json", "K3.json")
with ZipFile(controls) as zipped:
    if sorted(zipped.namelist()) != sorted(names):
        raise ValueError("Unexpected controls ZIP members")
    files = {name: zipped.read(name) for name in names}
if sha(files[policy_name]) != approved:
    raise ValueError("Replay policy fingerprint mismatch")
policy = json.loads(files[policy_name])
if (policy["candidate"], policy["mode"], policy["scope"]) != ("codebert_combined", "combined", "candidate_development_replay"):
    raise ValueError("Unexpected replay scope")
if policy["gpu_uuid"] != "GPU-50fd6367-0156-1ad1-3f3f-11bd4b082f67":
    raise ValueError("Unexpected session-4 GPU")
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
names = ("index.json", "environment.json", "parity.json", "checkpoint.json", "resources.json", "historical.json", "platform.json")
index = json.loads((output / "index.json").read_bytes())
if index["policy_sha256"] != approved or set(index["files"]) != set(names[1:]):
    raise ValueError("Receipt inventory mismatch")
for key, pin in index["files"].items():
    if sha((output / key).read_bytes()) != pin:
        raise ValueError(f"Receipt mismatch: {key}")
bundle = working / "codebert-combined-session4-replay-results.zip"
with ZipFile(bundle, "x") as zipped:
    for key in names:
        zipped.write(output / key, key)
print("Index SHA-256", sha((output / "index.json").read_bytes()))
print("Bundle SHA-256", sha(bundle.read_bytes()))
```

Return the seven-receipt ZIP and both printed hashes privately. Use the v2 comparator with the replay policy, original replay ZIP and session-4 reference directory for environment evidence.

## Approved session-4 development replay

The operator approved only the `codebert_code` development replay on `GPU-50fd6367-0156-1ad1-3f3f-11bd4b082f67`, subject to live environment revalidation. The separate `operator-approval.replay-v2.json` has SHA-256 `6c3c31507f9283c618ed7dbf8db67f3b72757f4f209710e8b79be8d20324459d`.

The operator approved the code-only semantics. The separate approval record SHA-256 is `32a1f363cc7a33a5c5aa7bef93409623813ca311610d4072d8d29aa1f4718a7b`. The reviewed semantic payload SHA-256 is `911d3f0ac3e1f915a6dc44b44098a771929c19740143921a6ea01f37a38ea140`. The original draft and evidence remain preserved. Research-negative does not establish commit security.

The replay manifest SHA-256 is `bea1536139cd8bd8b557035ad9d7cbd1e61c08295c019b36c0013eccbe62e3f2`. The verified package binds the original checkpoint, reviewed semantics and native reference. Keep Internet off. Attach the two replay transports privately and run the cell once with the approved digest below. The runner checks the live environment, exact parity, checkpoint, resources and both scoring paths. It records the instantiated tokenizer class. Stop on any failure and preserve private logs and receipts.

```python
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

working = Path("/kaggle/working")
def transport(name, digest, size):
    matches = []
    for path in Path("/kaggle/input").rglob(name + "*"):
        if path.name not in {name, name + ".bin"} or not path.is_file() or path.stat().st_size != size:
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                matches.append(path)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one verified attachment for {name}")
    return matches[0]

archive = transport("codebert_code-candidate_development_replay.zip", "e779169739d751ea51f45b5b6628342695d02de456cf4f210b77990fd689cd3e", 517539955)
controls = transport("codebert-code-session4-replay-controls.zip", "d798f79d56f7da190d53cca530f2d0006d52e5696cc5a766b52a807a48506438", 109688)
approved = "40832d65bc09638e7b0b3a3c151a6929b582c7be0f9cc3ca6878dd421c8f534d"
expected = "40832d65bc09638e7b0b3a3c151a6929b582c7be0f9cc3ca6878dd421c8f534d"
if approved != expected:
    raise ValueError("Explicit session-4 approval required")
base = working / "codebert-code-session4-replay-controls"
output = working / "codebert-code-session4-replay-results"
policy_name = "execution-policy.final-for-approval.json"
runner = "kaggle_candidate_replay_v2.py"
shared = "kaggle_compatibility_replay.py"
probe = "kaggle_environment_probe.py"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

if sha(controls.read_bytes()) != "d798f79d56f7da190d53cca530f2d0006d52e5696cc5a766b52a807a48506438":
    raise ValueError("Controls ZIP fingerprint mismatch")
names = (policy_name, runner, shared, probe, "K1.json", "K2.json", "K3.json")
with ZipFile(controls) as zipped:
    if sorted(zipped.namelist()) != sorted(names):
        raise ValueError("Unexpected controls ZIP members")
    files = {name: zipped.read(name) for name in names}
if sha(files[policy_name]) != approved:
    raise ValueError("Replay policy fingerprint mismatch")
policy = json.loads(files[policy_name])
if (policy["candidate"], policy["mode"], policy["scope"]) != ("codebert_code", "code", "candidate_development_replay"):
    raise ValueError("Unexpected replay scope")
if policy["gpu_uuid"] != "GPU-50fd6367-0156-1ad1-3f3f-11bd4b082f67":
    raise ValueError("Unexpected session-4 GPU")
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
names = ("index.json", "environment.json", "parity.json", "checkpoint.json", "resources.json", "historical.json", "platform.json")
index = json.loads((output / "index.json").read_bytes())
if index["policy_sha256"] != approved or set(index["files"]) != set(names[1:]):
    raise ValueError("Receipt inventory mismatch")
for key, pin in index["files"].items():
    if sha((output / key).read_bytes()) != pin:
        raise ValueError(f"Receipt mismatch: {key}")
bundle = working / "codebert-code-session4-replay-results.zip"
with ZipFile(bundle, "x") as zipped:
    for key in names:
        zipped.write(output / key, key)
print("Index SHA-256", sha((output / "index.json").read_bytes()))
print("Bundle SHA-256", sha(bundle.read_bytes()))
```

Return the seven-receipt ZIP and both printed hashes privately. Use the v2 comparator with the replay policy, original replay ZIP and session-4 reference directory for environment evidence.

## Verified code-only development replay

The trusted host comparison passed on session 4. All 323 canonical commits across 63 repositories matched exactly in all three comparisons. The summary SHA-256 is `aa44d4a6dcb73eb6f370faf49159736b7b92486ef42508aa3668896826e89dbd`. The original receipts and comparison are under `replay-v2/session4/verified-results`. The raw reference SHA-256 is `ff062690c7eede4ec2a66e99223f21a638f26cae9021743a6b6094627814e7b2`. The canonical batches alone hash to `bcf0dc7f65d79209686bf27421fefe6ad356b40af8e010d06d8709b6e8a8f5d8`.

All 81 batches matched pre-padding IDs, padded IDs and attention masks, including the final three rows. The 310 strict patch prefixes were preserved. All three comparisons had zero signed and absolute differences, zero violations and zero class disagreements. The minimum threshold margin was 0.000061005353927612305. The tokenizer was RobertaTokenizer and the checkpoint loaded cleanly as RobertaForSequenceClassification. Both paths used FP32 parameters, FP16 CUDA autocast and FP32 softmax column 1.

| Stage | Seconds | Peak allocated bytes | Peak reserved bytes | End free bytes |
|---|---:|---:|---:|---:|
| Parity | 15.070 | 0 | 0 | 15,526,068,224 |
| Checkpoint | 14.857 | 499,891,712 | 555,745,280 | 14,970,322,944 |
| Resources | 15.272 | 735,749,632 | 746,586,112 | 14,750,121,984 |
| Historical | 20.197 | 736,012,800 | 746,586,112 | 15,473,639,424 |
| Platform | 18.557 | 736,011,776 | 746,586,112 | 14,750,121,984 |

Reproduce the comparison from the repository root without inference.

```powershell
$Root = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'platform-runtime'
$Candidate = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'codejit-e12/platform-verification/kaggle-t4-compatibility-v1/remaining-transformer-preparation/codebert_code'
$Replay = Join-Path $Candidate 'replay-v2/session4'
python -B platform/backend/scripts/prepare_candidate_replay_v2.py compare `
  --root $Root --evidence (Join-Path $Candidate 'reference-v2/session4') `
  --archive (Join-Path $Replay 'codebert_code-candidate_development_replay.zip') `
  --policy (Join-Path $Replay 'execution-policy.final-for-approval.json') `
  --policy-sha256 40832d65bc09638e7b0b3a3c151a6929b582c7be0f9cc3ca6878dd421c8f534d `
  --results (Join-Path $Replay 'verified-results') --index-sha256 76e2cacf2ed97aee5ce3f29fc4e790f8a7ee42deb4b329c55969d9688896d873
```

## Approved CodeBERT combined reference

The operator approved only the combined tokenizer reference on session-4 GPU `GPU-50fd6367-0156-1ad1-3f3f-11bd4b082f67`. The separate approval record SHA-256 is `33fe86bcab833430de0ec9db1b08a0a91288654d58b60774cc38cfef1e99f3ec`.

The pinned builder uses BOS, message, EOS, EOS, patch, EOS. It allocates 252 content slots with an initial 64-token message budget, reserves patch capacity and returns unused patch capacity to the message. It decodes the first 32,768 raw patch bytes with UTF-8 replacement. The 323 canonical inputs use dynamic padding and explicit masks across 81 batches, ending with three rows.

Attach the original combined reference archive and its named session-4 controls privately. Keep Internet off. Run the cell once with the approved digest below. The runner revalidates the environment before generating the combined reference. Stop and preserve failure evidence if a gate fails.

```python
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

working = Path("/kaggle/working")
def transport(name, digest, size):
    matches = []
    for path in Path("/kaggle/input").rglob(name + "*"):
        if path.name not in {name, name + ".bin"} or not path.is_file() or path.stat().st_size != size:
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                matches.append(path)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one verified attachment for {name}")
    return matches[0]

archive = transport("codebert_combined-tokenizer_reference_only.zip", "896717bceafbe5a41163a6079310ae73be3fe3eebcf322b1961d1bb77e5721ef", 17930887)
controls = transport("codebert-combined-session4-reference-controls.zip", "283f03a709e1849de2ce364d5d43a8bd47b59b68cd0fd53a911edea565b63dee", 109635)
approved = "365eca663d1251c0bd1843475402359f7e8155d268936f0846ee31a67dbfe0cf"
expected = "365eca663d1251c0bd1843475402359f7e8155d268936f0846ee31a67dbfe0cf"
if approved != expected:
    raise ValueError("Explicit session-4 approval required")
base = working / "codebert-combined-session4-reference-controls"
output = working / "codebert-combined-session4-reference-results"
policy_name = "execution-policy.final-for-approval.json"
runner = "kaggle_candidate_replay_v2.py"
shared = "kaggle_compatibility_replay.py"
probe = "kaggle_environment_probe.py"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

if sha(controls.read_bytes()) != "283f03a709e1849de2ce364d5d43a8bd47b59b68cd0fd53a911edea565b63dee":
    raise ValueError("Controls ZIP fingerprint mismatch")
names = (policy_name, runner, shared, probe, "K1.json", "K2.json", "K3.json")
with ZipFile(controls) as zipped:
    if sorted(zipped.namelist()) != sorted(names):
        raise ValueError("Unexpected controls ZIP members")
    files = {name: zipped.read(name) for name in names}
if sha(files[policy_name]) != approved:
    raise ValueError("Reference policy fingerprint mismatch")
policy = json.loads(files[policy_name])
if (policy["candidate"], policy["mode"], policy["scope"]) != ("codebert_combined", "combined", "tokenizer_reference_only"):
    raise ValueError("Unexpected reference scope")
if policy["gpu_uuid"] != "GPU-50fd6367-0156-1ad1-3f3f-11bd4b082f67":
    raise ValueError("Unexpected session-4 GPU")
pins = {runner: policy["orchestration_sha256"], shared: policy["shared_runner_sha256"],
        probe: policy["environment_probe_sha256"], **policy["environment_sha256"]}
for name, pin in pins.items():
    if sha(files[name]) != pin:
        raise ValueError(f"Control fingerprint mismatch: {name}")
with archive.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != policy["archive_sha256"]:
        raise ValueError("Reference archive mismatch")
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
names = ("index.json", "environment.json", "reference.json", "reference-receipt.json")
index = json.loads((output / "index.json").read_bytes())
if index["policy_sha256"] != approved or set(index["files"]) != set(names[1:]):
    raise ValueError("Receipt inventory mismatch")
for key, pin in index["files"].items():
    if sha((output / key).read_bytes()) != pin:
        raise ValueError(f"Receipt mismatch: {key}")
bundle = working / "codebert-combined-session4-reference-results.zip"
with ZipFile(bundle, "x") as zipped:
    for key in names:
        zipped.write(output / key, key)
print("Index SHA-256", sha((output / "index.json").read_bytes()))
print("Bundle SHA-256", sha(bundle.read_bytes()))
```

Return the ZIP privately with both printed SHA-256s. The host will verify the 323 canonical commits, 63 repositories, 81 batches, final batch of three, native IDs and masks. Semantic review and classifier replay require separate decisions.
