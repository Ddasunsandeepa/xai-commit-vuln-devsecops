# Model artifact inventory

Operator audit of explicitly approved paths at commit `29d130716563220d7155a1421c8e62735b6ccbf1`. This is a local artifact snapshot, not an inference certification. No sealed allocation, raw records, prediction files or dataset partitions were read. No models were loaded or executed.

## Transformer candidates

| Model | Checkpoint/tokenizer directory | Recorded tuned threshold | Token length | Patch bytes | Message budget |
|---|---|---:|---:|---:|---:|
| codejit-codebert-message | reports/codejit_codebert_v3/message/message/best_model | 0.37 | 256 | 32768 | 64 |
| codejit-codebert-code | reports/codejit_codebert_v3/code/code/best_model | 0.17 | 256 | 32768 | 64 |
| codejit-codebert-combined | reports/codejit_codebert_v3/combined/combined/best_model | 0.14 | 256 | 32768 | 64 |
| codejit-graphcodebert-message | reports/codejit_graphcodebert_v3/message/message/best_model | 0.26 | 256 | 32768 | 64 |
| codejit-graphcodebert-code | reports/codejit_graphcodebert_v3/code/code/best_model | 0.24 | 256 | 32768 | 64 |
| codejit-graphcodebert-combined | reports/codejit_graphcodebert_v3/combined/combined/best_model | 0.2 | 256 | 32768 | 64 |

All six CodeJIT directories contain `config.json`, `tokenizer.json` and `tokenizer_config.json`; all lack transformer weight files. No `model.safetensors`, `pytorch_model.bin`, or weight index is in the directly inspected directories. Architecture is RobertaForSequenceClassification, model type roberta. GraphCodeBERT is a sequence classifier without explicit data-flow graph input. Tokenizer is RobertaTokenizer with advertised limit 512; actual research input limit is 256. The 64-token message budget is dynamic: unused code capacity can be reassigned to the message. The raw patch prefix is capped separately at 32,768 bytes. Reports record seed 42, train 1,263 and validation 323; no held-out evaluation was inspected.

The six thresholds above are recorded development-validation selections, not deployed or newly tuned thresholds. They supersede earlier conversation snapshots only for this exact source commit. Registry preprocessing identifiers describe the inspected code snapshot; they are not independently validated inference reimplementations.

`models/codebert_v3/best_model/` and `models/codebert_previose/best_model/` contain config/tokenizer metadata but no transformer weights. Both configurations identify RobertaForSequenceClassification; tokenizer advertised limit is 512. Big-Vul v3's script uses `func_before` and 256 input tokens; exact checkpoint linkage remains unverified. Its selected threshold is unknown. The legacy directory records threshold 0.42000481486320496 in `models/codebert_previose/best_threshold.json`, but the checkpoint linkage, input limit, preprocessing and label mapping remain unknown. Its validation metric was not used to select a platform model.

## Serialized baseline artifacts

- `big-vul-structural-a`: `models/ExpA_best_model.pkl`, `models/ExpA_scaler.pkl`. Present, unverified.
- `big-vul-structural-b`: `models/ExpB_best_model.pkl`, `models/ExpB_scaler.pkl`. Present, unverified.
- `big-vul-structural-c`: `models/ExpC_best_model.pkl`, `models/ExpC_scaler.pkl`. Present, unverified.
- `big-vul-structural-d`: `models/ExpD_best_model.pkl`, `models/ExpD_scaler.pkl`. Present, unverified.
- `big-vul-tfidf-word`: `models/tfidf_word_lr.pkl`, `models/tfidf_word_vectorizer.pkl`. Present, unverified.
- `big-vul-tfidf-char`: `models/tfidf_char_lr.pkl`, `models/tfidf_char_vectorizer.pkl`. Present, unverified.
- `big-vul-tfidf-legacy-lr`: `models/tfidf_lr_model.pkl`, `models/tfidf_vectorizer.pkl`. Present, unverified.
- `big-vul-tfidf-legacy-svm`: `models/tfidf_svm_model.pkl`, `models/tfidf_vectorizer.pkl`. Present, unverified.

These groups account for 15 unique pickle files (legacy LR/SVM share a vectorizer). No pickle bytes were deserialized. Actual serialized estimator types, feature ordering, tokenizer/vocabulary compatibility, deployment thresholds and training-run linkage are not established. The architecture field stays null rather than inferring contents from filenames. Legacy baseline threshold tuning against a test partition is a methodological limitation visible in the relevant script; no corresponding test data or metrics were read.

## Integrity, availability and language scope

- 16 registry records: 8 transformer candidates missing weights, 8 serialized baseline groups present but unverified. None is inference-ready.
- Local metadata byte hashes are recorded as snapshot fingerprints, not independent evidence of training provenance. Historical E10 message/code GraphCodeBERT weight hashes are retained only where present and syntactically valid. Missing weights cannot be checked against them.
- Expected historical hashes may differ across research snapshots; do not silently select a weight file using an earlier conversation's hash. Windows line endings can affect raw metadata fingerprints.
- Model label mapping/replay, checkpoint completeness, tokenizer compatibility and numerical execution have not been verified. Config presence is only partial compatibility evidence.
- No model is registered as experimentally validated for an individual language. Big-Vul's C/C++ source filtering supports candidate compatibility only; CodeJIT project descriptions do not establish language-specific changed-file compatibility. PHP, Python, JavaScript and C# prediction support is not claimed.
- Big-Vul GraphCodeBERT/v4 and multi-seed scripts exist, but no additional model run is registered merely because a training script exists. Hunk-aware models and other experiment variants are not automatically enrolled.

## Approved inspection boundary

Inspection was limited to the six explicit CodeJIT v3 `results.json` and `best_model` directories, two Big-Vul model directories, explicitly named top-level baseline files, the E10 development message/code pilot summaries for expected weight hashes, and the relevant training/preprocessing scripts. No recursive research-data scan or external download occurred. `approved-artifacts.v1.json` lists exact optional artifact-check targets; the API never probes them.

Missing blockers: operator recovery of authentic weights; trusted checksum verification; complete model/tokenizer/label mapping; pinned inference dependencies; exact preprocessing replay; language evidence and an authorized worker lifecycle. A recovered file must not make a model ready automatically.
