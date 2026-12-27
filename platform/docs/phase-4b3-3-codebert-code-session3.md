# CodeBERT code-only session-3 reference

The operator approved only the native tokenizer reference for `codebert_code` `e12-original-v1` on the selected session-3 T4. The separate approval record has SHA-256 `40362e20a31e7678b6ecb0b3bbfc0487686bf96247949b2be6934e30cbb28734`.

## Execute once in the reviewed private notebook

Keep Internet off. Set `source` to the directory containing the original reference archive and named controls transport. Use one copy of each file, either .zip or .zip.bin. The runner revalidates the live environment before using the historical builder and padding. The first 32,768 patch bytes decode as UTF-8 with replacement. Native BOS and EOS surround up to 254 patch tokens. The reference excludes message tokens and classifier weights. Stop on failure and keep the private logs.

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

archive = transport("codebert_code-tokenizer_reference_only.zip")
controls = transport("codebert-code-session3-reference-controls.zip")
approved = "631edcb09a38027c9850faf62c449967f170453d2df59aa246bfca00e9926689"
expected = "631edcb09a38027c9850faf62c449967f170453d2df59aa246bfca00e9926689"
if approved != expected:
    raise ValueError("Explicit session-3 approval required")
base = working / "codebert-code-session3-reference-controls"
output = working / "codebert-code-session3-reference-results"
policy_name = "execution-policy.final-for-approval.json"
runner = "kaggle_candidate_replay_v2.py"
shared = "kaggle_compatibility_replay.py"
probe = "kaggle_environment_probe.py"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

if sha(controls.read_bytes()) != "9b12d269350cfbd1e885896a86547fce92c5dfdfd4bdd4ac74aeeac0a5158dde":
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
if policy["gpu_uuid"] != "GPU-3da59f8c-6c14-1e85-f77f-d1effbaae8b6":
    raise ValueError("Unexpected session-3 GPU")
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
bundle = working / "codebert-code-session3-reference-results.zip"
with ZipFile(bundle, "x") as zipped:
    for key in names:
        zipped.write(output / key, key)
print("Index SHA-256", sha((output / "index.json").read_bytes()))
print("Bundle SHA-256", sha(bundle.read_bytes()))
```

Return the ZIP privately with both printed SHA-256s. The host will verify the 323 canonical commits, 63 repositories, 81 batches, final batch of three, native IDs and masks. Semantic review and classifier replay require separate decisions.
