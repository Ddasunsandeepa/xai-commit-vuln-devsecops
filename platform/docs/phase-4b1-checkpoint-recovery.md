# Phase 4B.1: authentic checkpoint recovery tooling

This report preserves the Phase 4B.1 audit. The subsequent checkpoint recovery, historical fingerprint correction and native diagnostics are recorded in the [Phase 4B.2 report](phase-4b2-offline-inference.md).

## Current outcome

The operator has not supplied a recovery archive or directory. Authentic recovery is **blocked**, and no trained checkpoint has been recovered, staged, loaded or replayed. The existing approved directory has metadata/tokenizer files but no `model.safetensors`. No model or pretrained substitute was downloaded. Registry readiness and scan execution remain disabled.

Selected identity: `codejit-graphcodebert-code`, registry version `research-v3-29d1307`. The fixed operator reference is `platform/backend/app/intelligence/recovery/trusted-evidence.v1.json`, audited against the source commit recorded there. Approved historical evidence is `reports/codejit_explainability_v1/code_pilot/summary.json`.

Expected historical weight SHA256:

```text
e045bb03c82c60ebf85e9c29864e10c189d44ae26c0a9bcf05eeb7667b0dc6f7
```

Expected historical config SHA256:

```text
a4739183b428522b544fc891a84943308dd34b1bdf4ced8b08e823bf834076c7
```

Observed recovered weight checksum: **unavailable**, because no recovery input exists. Local approved tokenizer byte fingerprints and exact source-script fingerprints are recorded separately; they are not independent archived training digests. Byte hashes may differ after CRLF conversion. Do not normalize or edit a recovered checkpoint to force a match: retain original bytes and resolve discrepancies explicitly.

## Operator commands

Run from repository root. The CLI uses only the Python standard library, not the FastAPI or ML runtime.

```powershell
python platform/backend/scripts/checkpoint_recovery.py status
python platform/backend/scripts/checkpoint_recovery.py environment --probe-torch
```

When the operator has the authentic recovery ZIP, supply it explicitly. External paths are allowed only as explicitly supplied local input files; archives placed inside this repository must live under ignored `platform/.recovery-inputs/`. No automatic search of user folders or research directories occurs.

```powershell
$RecoveryArchive = 'C:\operator-selected\authentic-checkpoint.zip'
python platform/backend/scripts/checkpoint_recovery.py inspect-zip --archive $RecoveryArchive --member-prefix best_model
python platform/backend/scripts/checkpoint_recovery.py stage-zip --archive $RecoveryArchive --member-prefix best_model
```

Allowed archive layouts are exact files at the archive root (omit `--member-prefix`), under `best_model`, or under `reports/codejit_graphcodebert_v3/code/code/best_model`. Other archive contents are rejected, even if the chosen checkpoint is also present. Do not supply a complete dataset/repository archive containing sealed material. Have the archive owner produce a checkpoint-only bundle first.

For an explicitly recovered directory containing only approved files:

```powershell
$RecoveredCheckpoint = 'C:\operator-selected\graphcodebert-code-v3'
python platform/backend/scripts/checkpoint_recovery.py stage-directory --source $RecoveredCheckpoint
```

The only original in-repository directory accepted as a directory source is `reports/codejit_graphcodebert_v3/code/code/best_model`; this does not make missing weights appear. No in-repository data/report search is permitted. Recovery inputs under the dedicated ignored input root are also accepted.

Staging returns a generated `recovery-<32 hexadecimal digits>` ID. Use that exact ID, not a filesystem path:

```powershell
$RecoveryStage = 'recovery-REPLACE_WITH_RETURNED_32_HEX_ID'
python platform/backend/scripts/checkpoint_recovery.py hashes --stage-id $RecoveryStage
python platform/backend/scripts/checkpoint_recovery.py verify --stage-id $RecoveryStage
```

Each command writes a fresh machine-readable report under ignored `platform/.recovery-reports/report-<uuid>.json` and prints only status/report ID plus stage ID or a fixed rejection code. Verification exits **2** whenever readiness remains blocked; metadata inspection/staging success is not approval. `status` is informational and exits 0 while explicitly reporting the no-input block. Reports contain approved artifact filenames, hashes and fixed findings, not source paths or raw model/source content. Do not publish operator reports without review.

## Staging and archive security

The staging root is fixed at ignored `platform/.recovery-staging/`. Every attempt gets a new directory and uses exclusive file creation; existing research/checkpoint files are never overwritten. Only these names are accepted: `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.json`, `merges.txt`. Pickle/PyTorch bin/optimizer states, scripts, executables and all unrelated contents are rejected. This first workflow supports one unsharded safetensors file; sharded/ZIP64/multidisk/encrypted recovery is not supported.

Inspection validates original ZIP filenames before Windows separator normalization, so backslashes, NULs, absolute/drive paths, traversal and non-normalized names fail. Case-insensitive duplicates, file/directory conflicts, links, reparse points, special files, executable permissions and unapproved locations fail. The ZIP central directory is bounded before Python allocates all entry objects. Extraction streams only approved entries and never calls `extractall()`.

Default caps: compressed archive 1 GiB; each file 1 GiB; total decompressed content 1.5 GiB; 32 entries; 100:1 expansion ratio; central directory at most 32 KiB. Stream sizes and CRC are checked during copying. JSON/safetensors headers are separately capped at 16 MiB. Directory staging inspects at most 33 direct entries, never recurses, and applies file/total limits.

All source/staging/report path components are checked for symbolic links/reparse redirects. File descriptor identities are compared after opening. Operators must use private directories on trusted local storage; these checks are not a claim of a sandbox against a hostile administrator concurrently rewriting filesystem ancestors. Failed streaming can leave a partial isolated staging directory, which remains unverified and must not be used for execution.

## Verification states

The JSON report separates artifact presence, expected-hash integrity, structural configuration compatibility, inference loadability (`not_tested`), development replay (`false`) and platform approval (`false`). A matched weight/config hash pair links bytes to the recorded E10 checkpoint reference; it does not prove scientific correctness, language support or deployment readiness.

The verifier checks safetensors header/offset/shape structure without loading tensors or native ML code; verifies the classifier output shape where present; validates RoBERTa architecture and tokenizer resources; rejects remote/custom-code configuration; and compares explicit historical and approved-local metadata fingerprints. Full native loader compatibility remains untested.

The approved original config omits `num_labels`, `id2label` and `label2id`. Training code explicitly constructs two labels and extracts column 1, but those facts do not substitute for checkpoint-specific label mapping verification. Missing/generic label mappings block automatic configuration compatibility. Do not edit the historical checkpoint to add labels. Phase 4B.2 needs a reviewed external label-mapping attestation tied to the authentic hash and source provenance, plus numerical replay. A label-attestation mechanism is not silently implemented here.

Even a synthetic fixture with matched hashes and explicit compatible metadata cannot promote readiness: `reject_promotion` always refuses. No registry mutation or inference endpoint exists. There is no model deserialization, automatic download, external AI request, Celery execution, database/RLS change or held-out evaluation.
