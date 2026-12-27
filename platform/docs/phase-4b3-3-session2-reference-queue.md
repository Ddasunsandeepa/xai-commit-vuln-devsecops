# Session-2 tokenizer reference queue

The following packages are under `kaggle-t4-compatibility-v1/remaining-transformer-preparation/<candidate>/reference-v2/`. Each directory contains `<candidate>-tokenizer_reference_only.zip`, `reference-controls.zip`, the manifest, an unapproved policy, semantic evidence and a pending semantic draft. The packages exclude weights, dataset labels and frozen predictions.

| Candidate | Archive bytes | Archive SHA-256 | Controls SHA-256 | Reference policy SHA-256 | Semantic evidence SHA-256 |
| --- | ---: | --- | --- | --- | --- |
| graphcodebert_message | 17930923 | `f4a68a00230b9266aad9c9c5ba2fce6e690fa52789f4cf159bb910a0979d9045` | `4353bb2999a64d3394f555fa8b5325666b67c5cc1cc30006e40be76f27b3c7b8` | `88c956a822b14fbc0fb18dfa6427b26c01214cf59dc17e2bf6d28e16396a2a37` | `eb8e0acb0b3637248ed40ead163b710074c4e40d4f43e0c5d579e24fad7dd3ce` |
| codebert_code | 17930875 | `7cf9d5d4bba41659e89e757a369d90adf9d861e292986ccf3d22246238cd4e67` | `0e8003b7677dca1461971a9ee0082a8587c3b3d37c70fdb9f7d2b317c50f0e62` | `a082b8788956b0d093b4bddf0f73c329835cacaefaf00c66267fea5d24474f9d` | `3803842285afd8b359db3c3a8a89c8ec8ff4a71f2c0ff1c5f329f2b635dbf167` |
| codebert_combined | 17930887 | `896717bceafbe5a41163a6079310ae73be3fe3eebcf322b1961d1bb77e5721ef` | `52dd8662b67b6b5d045f2ce2961a06175c680038f503520ee28a78482f3b9b45` | `2d9fa7d90961a663bc8d80048bd84475313557bfa83e6582b8d04ac5c28f6bb0` | `c400db4ccd50245516e1c10ac277174af79e83f3491beb26a919b15b73bb1f0e` |
| codebert_message | 17930884 | `0f5e4b822f54953645759b7c3f2589bdf1558beeb18cb042631702cd79f69c9d` | `33f876fb4485e14a188a826246f3c138f8b4f9b0cd2cc564ff7a2aac31a079d5` | `2cabd69dd5c9f99429be43078cce7557c1ee221c4cac4e90a6ce149bd38ff5eb` | `768c8d34f3fa009f2b5a0f2ff590a26272842272d704768471113c026c243356` |

## Semantic review decisions

The host verified the GraphCodeBERT message-only reference against the session-2 policy and original runtime. The summary in `graphcodebert_message/reference-v2/verified-reference-results/host-reference-verification.json` has SHA-256 `05efd1d63d8c150c8e9a8dcdc9e997fefe2f76aefb76355bf7cd1f57fb350684`. The 323 sequences spanned 4–256 tokens including BOS and EOS. Of these, 147 exceeded 64 content tokens and 10 reached length 256. Decoding the native byte-level vocabulary matched the exact message bytes for every uncapped row and a message prefix for every capped row. The pinned builder encodes only the message in this mode. The reference took 10.332 seconds. The semantic draft awaits explicit review.

Each decision applies only to the indicated original checkpoint, version `e12-original-v1`. The pinned GraphCodeBERT wrapper delegates to the shared CodeBERT trainer. The CodeBERT candidates use the shared trainer directly. The four original source fingerprints are in each evidence file. The proposed interpretation for each checkpoint is direct binary dataset targets for cross-entropy, class 0 research-negative, class 1 research-positive, FP32 softmax column 1 and classification at score >= 0.5. These labels do not establish real-world vulnerability ground truth or probability calibration. Review each evidence fingerprint separately.

| Candidate | Checkpoint SHA-256 | Historical input |
| --- | --- | --- |
| graphcodebert_message | `f11d3796530f94931d1b099ca7499009e78ffe87abcce4802fe949d1afbebcfe` | BOS, up to 254 message tokens, EOS. No 64-token cap. |
| codebert_code | `5eab7ea54c7568e87e50682cc642b066b9116b594c1f678c1a91abbd7e22ad1d` | BOS, up to 254 patch tokens, EOS. |
| codebert_combined | `259646cd800367283dc3baef3b67b570653a27334d73f76d153e2954f64a9287` | BOS, message, EOS, EOS, patch, EOS. Initial 64-token message budget with historical redistribution. |
| codebert_message | `1e9f9718e0f5aca5c68f223a0e7cc0a42a3c2e4f7a61d6c5773d4a0a5bc4b82c` | BOS, up to 254 message tokens, EOS. No 64-token cap. |

## One reference cell per approved candidate

The operator approved only the `graphcodebert_message` tokenizer reference on the session-2 GPU. The separate `operator-approval.reference-v2.json` has SHA-256 `ec5991239a6080af42e2845f28333260fec2f9c74653dc8fdfe8bcd2a5e025df`. The cell below is set for that run. Later candidates require separate approvals.

Run in the private notebook with Internet off. Set the candidate, input directory and explicitly approved reference digest. Use the two files from that candidate's directory. The runner checks the live session before generating 81 batches for 323 canonical commits across 63 repositories. Return the four JSON files and printed index digest privately. Stop and preserve any failure evidence. Complete host reference review, semantic approval, separate replay approval and trusted numerical comparison before advancing to the next candidate.

```python
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

candidate = "graphcodebert_message"
approved = "88c956a822b14fbc0fb18dfa6427b26c01214cf59dc17e2bf6d28e16396a2a37"
source = Path("/kaggle/working")
working = Path("/kaggle/working")
settings = {
    "graphcodebert_message": (
        "88c956a822b14fbc0fb18dfa6427b26c01214cf59dc17e2bf6d28e16396a2a37",
        "f4a68a00230b9266aad9c9c5ba2fce6e690fa52789f4cf159bb910a0979d9045",
        "4353bb2999a64d3394f555fa8b5325666b67c5cc1cc30006e40be76f27b3c7b8",
    ),
    "codebert_code": (
        "a082b8788956b0d093b4bddf0f73c329835cacaefaf00c66267fea5d24474f9d",
        "7cf9d5d4bba41659e89e757a369d90adf9d861e292986ccf3d22246238cd4e67",
        "0e8003b7677dca1461971a9ee0082a8587c3b3d37c70fdb9f7d2b317c50f0e62",
    ),
    "codebert_combined": (
        "2d9fa7d90961a663bc8d80048bd84475313557bfa83e6582b8d04ac5c28f6bb0",
        "896717bceafbe5a41163a6079310ae73be3fe3eebcf322b1961d1bb77e5721ef",
        "52dd8662b67b6b5d045f2ce2961a06175c680038f503520ee28a78482f3b9b45",
    ),
    "codebert_message": (
        "2cabd69dd5c9f99429be43078cce7557c1ee221c4cac4e90a6ce149bd38ff5eb",
        "0f5e4b822f54953645759b7c3f2589bdf1558beeb18cb042631702cd79f69c9d",
        "33f876fb4485e14a188a826246f3c138f8b4f9b0cd2cc564ff7a2aac31a079d5",
    ),
}
expected, archive_pin, controls_pin = settings[candidate]
if approved != expected:
    raise ValueError("Candidate-specific approval required")

def transport(name, pin):
    paths = [p for p in (source / name, source / (name + ".bin")) if p.is_file()]
    if len(paths) != 1 or hashlib.sha256(paths[0].read_bytes()).hexdigest() != pin:
        raise ValueError(f"Transport mismatch: {name}")
    return paths[0]

archive = transport(candidate + "-tokenizer_reference_only.zip", archive_pin)
controls = transport("reference-controls.zip", controls_pin)
runner = "kaggle_candidate_replay_v2.py"
shared = "kaggle_compatibility_replay.py"
probe = "kaggle_environment_probe.py"
name = "execution-policy.final-for-approval.json"
names = (name, runner, shared, probe, "K1.json", "K2.json", "K3.json")
with ZipFile(controls) as zipped:
    if sorted(zipped.namelist()) != sorted(names):
        raise ValueError("Unexpected controls inventory")
    files = {key: zipped.read(key) for key in names}
if hashlib.sha256(files[name]).hexdigest() != approved:
    raise ValueError("Policy mismatch")
policy = json.loads(files[name])
if (policy["candidate"], policy["scope"], policy["gpu_uuid"]) != (
    candidate, "tokenizer_reference_only", "GPU-ed999d09-49e4-306c-ae49-29a9622ccf0d"
):
    raise ValueError("Wrong execution scope or device")
pins = {runner: policy["orchestration_sha256"], shared: policy["shared_runner_sha256"],
        probe: policy["environment_probe_sha256"], **policy["environment_sha256"]}
for key, pin in pins.items():
    if hashlib.sha256(files[key]).hexdigest() != pin:
        raise ValueError(f"Control mismatch: {key}")
base = working / (candidate + "-session2-reference-controls")
output = working / (candidate + "-session2-reference-results")
base.mkdir()
for key, raw in files.items():
    with (base / key).open("xb") as stream:
        stream.write(raw)
subprocess.run([sys.executable, "-I", "-B", str(base / runner), "--archive", str(archive),
                "--policy", str(base / name), "--policy-sha256", approved,
                "--evidence", str(base), "--output", str(output)], check=True)
```

If the GPU changes, stop and use the H.2 bootstrap for fresh evidence. The existing rotation command accepts replay scope only. For pending references, use v2 `prepare-reference` with the newly reviewed environment policy and evidence in a new directory. Recheck the reference archive and obtain a fresh approval. Keep completed references bound to their original environment.
