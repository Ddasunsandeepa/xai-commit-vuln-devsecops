# Development replay protocol for Phase 4B.2

## Scope and authorization

Phase 4B.2 adds an isolated diagnostic runner and an operator-only replay callable. Development replay awaits authorization. The sealed 385-commit allocation, labels, patches, predictions and derived metrics are excluded. Phase 4B.2 read no dataset rows or prediction files.

Before replay, the operator must explicitly provide the authentic checkpoint and approved development fixtures. Recover bytes without editing them; require the trusted historical weight/config digest and documented tokenizer provenance. Resolve checkpoint-specific label mapping via reviewed evidence/attestation rather than overwriting a research config. Establish a reviewed complete inference dependency lock. A public catalog's metadata cannot authorize replay or platform deployment.

## Verified original preprocessing contract

Approved sources: `src/train_codejit_graphcodebert.py`, `src/train_codejit_codebert.py`, `src/run_codejit_large_baselines.py`. The wrapper fixes `microsoft/graphcodebert-base` and delegates to the shared classifier. Exact source byte hashes and the audited commit are recorded in the fixed recovery evidence document.

| Property | Source-established behavior |
|---|---|
| Unit | CodeJIT commit-level input; code-only uses patch text, not the commit message |
| Raw patch | Loader decompresses original gzip to bytes; verifies declared byte count and presence of `diff --git ` |
| Prefix | `raw[:32768]`, slicing bytes before decoding; it is not 32,768 characters |
| UTF-8 | Decode the selected prefix with `errors='replace'`; a split multi-byte character produces replacement text |
| Tokenization | `tokenizer.encode(patch, add_special_tokens=False, truncation=False, verbose=False)` |
| Truncation | Keep the first 254 raw token IDs; prefix truncation, not the final/right-hand code region |
| Special tokens | Prepend tokenizer BOS, append EOS: `<s> patch-prefix </s>`; saved IDs BOS 0, EOS 2 |
| Input length | At most 256 IDs including BOS/EOS; tokenizer advertised limit 512 is not the research limit |
| Message budget | Common config records 64, but this code-only branch does not use message tokens |
| Batch padding | `tokenizer.pad({'input_ids': sequences}, padding=True, return_tensors='pt')`, dynamically to the longest sequence in the batch, not always 256 |
| Padding side | Not explicitly recorded in the script/config; exact library default must be checked at runtime, not assumed verified |
| Attention mask | Returned by tokenizer padding and passed to the classifier. PAD ID is explicitly 1; exact mask behavior must be replay-tested |
| Architecture | `RobertaForSequenceClassification` / roberta sequence input; no explicit graph/data-flow construction |
| Label count | Training explicitly requests `num_labels=2`; recovered config must still be independently checked |
| Positive score | `softmax(logits.float(), dim=-1)[:, 1]` |
| Evaluation | `model.eval()`, `@torch.no_grad()`, original CUDA FP16 autocast; softmax converted to float32 |
| Thresholds | Historical baseline 0.50; separately tuned development threshold 0.24; no deployment threshold selected |

Saved tokenizer metadata: RobertaTokenizer, add_prefix_space=false, errors=replace, model_max_length=512. Original files record local_files_only=false/is_local=false as historical metadata. A future recovery loader must explicitly override network access; preserving those files does not authorize downloads. Config omits explicit num_labels/id2label/label2id; classifier tensor shape can help verify two outputs but cannot independently prove semantic positive mapping.

## Replay sequence

1. Inspect and stage an explicitly supplied checkpoint with the recovery CLI; retain JSON reports. Reject mismatch/missing expected trust rather than substituting pretrained weights.
2. Resolve missing mapping/provenance and prepare the isolated CPU environment with reviewed dependencies. Do not change research thresholds or partitions.
3. Load only the one authentic local safetensors checkpoint offline, CPU FP32, evaluation/no-gradient mode. Verify no missing/unexpected/mismatched model keys. Native loadability is a separate gate from a valid file header.
4. Use synthetic byte-boundary fixtures first: ASCII, multi-byte UTF-8 exactly across byte 32,768, short/empty patch, more than 254 raw IDs, variable-length batch padding and mask behavior. Compare exact intermediate bytes/text/IDs with the historical implementation; do not log private patch content.
5. After synthetic parity and explicit development-fixture approval, replay a predetermined development-only set pinned by hashes. The operator must authorize the exact fixture/prediction files before any are opened. No new training or data split occurs.
6. Predeclare numerical tolerance and precision/device settings before reading replay outcomes. Record positive-index scores, absolute differences and agreement at both historical 0.50 and development-tuned 0.24, clearly separated. The E10-C historical maximum replay error is evidence about that pilot, not a newly selected acceptance tolerance or a substitute for reproduction.
7. Report duration, memory and byte/token/changed-line coverage with the precise measurement method. No explanation of unseen code, calibration claim or vulnerable-line localization claim is permitted.
8. Record loadability, preprocessing parity, numerical replay and platform approval separately. A successful replay still does not activate a provider or change the immutable registry. Any platform promotion requires separate review and tenant-worker security validation.

## Exact currently available commands

```powershell
python platform/backend/scripts/checkpoint_recovery.py status
python platform/backend/scripts/checkpoint_recovery.py environment --probe-torch
python platform/backend/scripts/checkpoint_recovery.py inspect-zip --archive 'C:\operator-selected\checkpoint.zip' --member-prefix best_model
python platform/backend/scripts/checkpoint_recovery.py stage-zip --archive 'C:\operator-selected\checkpoint.zip' --member-prefix best_model
python platform/backend/scripts/checkpoint_recovery.py hashes --stage-id recovery-REPLACE_WITH_RETURNED_32_HEX_ID
python platform/backend/scripts/checkpoint_recovery.py verify --stage-id recovery-REPLACE_WITH_RETURNED_32_HEX_ID
```

The recovery CLI above preserves its Phase 4B.1 behavior. The Phase 4B.2 report documents the synthetic and authentic tokenizer parity commands and the replay callable. Replay requires an approved label attestation, the frozen development allocation, reviewed per-patch extraction provenance and a job policy binding fixture hashes and runtime identity to the predeclared E11 tolerance of 0.0001. Per-commit score evidence stays in the operator-controlled external output. [Phase 4B.2 report](phase-4b2-offline-inference.md)
