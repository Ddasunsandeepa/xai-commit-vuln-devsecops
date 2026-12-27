# Phase 4B.3.3 authoritative transformer runtime foundation

## Current authoritative status — 27 December 2026

All six candidates have verified development compatibility. Each reproduced all 323 frozen probabilities exactly across 63 repositories. The verification applies to each reviewed Kaggle T4 profile. Production inference remains disabled. [Phase 4B.3.3 completion report](phase-4b3-3-completion.md)

| Candidate | Current state |
| --- | --- |
| `graphcodebert_code` | [H.2 verified](phase-4b3-3-kaggle-h2-environment.md). The earlier local failure is preserved. |
| `graphcodebert_combined` | [Session 2 verified](phase-4b3-3-combined-session2.md). |
| `graphcodebert_message` | [Session 3 verified](phase-4b3-3-message-session3.md). Session-2 execution stopped at the GPU check. |
| `codebert_code` | [Session-4 development compatibility verified](phase-4b3-3-codebert-code-session4.md). |
| `codebert_combined` | [Session-4 development compatibility verified](phase-4b3-3-codebert-code-session4.md#verified-combined-development-replay). |
| `codebert_message` | [Session-4 development compatibility verified](phase-4b3-3-codebert-code-session4.md#verified-message-only-development-replay). |

The [session-4 reference queue](phase-4b3-3-codebert-code-session4.md) contains the current CodeBERT bindings. Complete each candidate's host comparison before advancing. The [session-2](phase-4b3-3-session2-reference-queue.md) and [session-3](phase-4b3-3-message-session3.md) records document earlier sessions. The sections below preserve the historical record, including earlier pending and blocked states.

## Historical record

**State on 15 December 2026:** artifact and development evidence verified, operator approval pending. No real tokenizer or checkpoint was loaded for this phase, and no replay or inference was executed. Production inference and platform approval remain disabled.

## Artifact and fixture evidence

The existing read-only staging status verified all ten receipts and raw artifact fingerprints. The historical prefix foundation recognizes the six `e12-original-v1` transformers only. The conventional pipelines and calibrator remain staged for their separate workflows.

| Development evidence | Verification |
|---|---|
| Train manifest | 1,263 commits, 326 repositories, SHA-256 `22fe1a4a193865c47ab1276752d82f4c4b7ca65c9128882a363df938be124981` |
| Validation manifest | 323 commits, 63 repositories, SHA-256 `1e284c9c6647b615fce51a9bb33a9da7112edf0fca33bdbb72d866e818ab15c1` |
| Manifest source | Exact Git blobs at `2ee92b85d36a9af93e3d061a9195fa261526fd1c`. Zero repository overlap |
| Frozen predictions | Six staged CSVs, 323 rows each. Exact size and hash matched the authoritative registry. All match validation identity, labels and canonical repository/commit order. Historical class decisions match threshold 0.5 |
| Extraction records | The finalization audit read the exact allowlisted pairs for 1,263 train and 323 validation identities. All matched their recorded patch digests and metadata bindings |
| Native input reference | Reviewed token IDs, dynamic padding and mask references for the six historical profiles are still needed |

The finalization audit opened only the exact extraction pairs derived from the two pinned manifests. See the finalization evidence below for digest coverage and the distinction between observed and recorded values. Keep the manifests, labels, historical predictions and evidence on the verification side of the runtime boundary. Only approved unlabeled message/patch inputs and the candidate identity should cross it. No independent evaluation contents were consulted.

## Semantic labels

The Phase 4B.2 attestation remains pending and is bound only to the original GraphCodeBERT code-only diagnostic. Shared CodeBERT training sends binary dataset IDs to cross-entropy and exports score column 1. The GraphCodeBERT wrapper selects its checkpoint family and delegates to the shared trainer. Review the four pinned source blobs listed in the existing label attestation, bind review to the weight and config digests of each candidate, and confirm the historical positive column before presenting any score as a positive-label probability. These are dataset-defined research labels and carry no verified real-world vulnerability classification.

## Runtime matrix

| Environment | Evidence | Historical prefix eligibility |
|---|---|---|
| Historical Tesla T4 | Recorded Python 3.13.15, torch 2.11.0+cu128, CUDA 12.8, Transformers 5.16.1, NumPy 2.1.3 and pandas 2.3.3. CUDA FP16 autocast, batch four | Historical reference profile |
| Local Windows | Python 3.12.10. Initial NVIDIA and WSL access failed. After restart, Windows reported a GTX 1650 Max-Q with 4,096 MiB total, 3,938 MiB free and driver 610.62. Docker Desktop was running on WSL 2 | Synthetic FP32 and FP16 autocast kernels passed. Batch-four model compatibility remains unverified |
| Phase 4B.2 diagnostic image | Image `sha256:4caf01339dd868c2376b173d75e7a8fc2a589e477de2bf05746303db53a4f855`, Python 3.10.22, torch 2.14.1+cu126, CUDA build 12.6, Transformers 5.18.0, Tokenizers 0.23.2, Safetensors 0.8.0, NumPy 2.2.6, pandas 2.3.3. Docker Engine 29.7.2. Package check passed | Post-restart FP32 and FP16 synthetic CUDA execution passed. Historical-parity replay and model batch-four capacity are pending |
| Proposed historical-prefix replay | Isolated Linux CUDA worker with Tesla T4 and historical versions above. One checkpoint at a time, CUDA FP16 autocast and batch four | Pending an approved image digest, native dependency lock, compatible device and resource measurement |
| Structural replay | Separate pinned FP32 batch-four contract with full-patch tokenization and window selection | Out of scope for the prefix adapter |

The proposed image still needs exact historical Tokenizers, Safetensors, Hugging Face Hub and transitive versions, trusted package hashes, a base image digest, and a measured CUDA/driver combination. A proposed starting resource envelope is one T4-class GPU, 8 GiB host RAM, two CPU cores, bounded scratch storage and one runtime bundle of roughly 503 MB. Free GPU memory, peak memory and timeout are unverified. Batch size and precision stay fixed if the worker cannot fit. No software was installed or rebuilt.

## Historical prefix and isolation contract

The foundation reuses the SHA-256-verified historical `build_tokens` Git function. The first 32,768 raw patch bytes decode as UTF-8 with replacement. Message-only and code-only use `BOS text EOS`, up to 254 content tokens. Combined uses `BOS message EOS EOS code EOS`, with a 64-token initial message budget and reuse of unused code capacity exactly as the historical builder defines. The native tokenizer supplies special IDs and dynamic padding. Historical replay explicitly builds all-one masks before padding with zeros. Preserve row order, groups of four and the actual short final batch. CUDA FP16 autocast covers forward execution and FP32 softmax yields class-column 1. The research threshold is 0.5.

The new contract validates unlabeled input identities and exact message and raw-patch digests against operator-owned approvals. The unavailable result contains candidate, model version and runtime file digests. There is no public endpoint, worker dispatch or checkpoint-loading entry point. The forward helper defines the CUDA-only computation contract for a future approved loader.

The approved future launcher must resolve a platform registry candidate and verify all four file pins before constructing one local native tokenizer and one evaluation-mode classifier. Mount only that candidate's read-only `runtime/` and a minimal trusted code/policy bundle. Deny networking, use a read-only root, drop capabilities, and apply resource and process limits. Require offline mode, local files only, disabled remote code, Safetensors, and clean native loading diagnostics. Keep arbitrary model paths, joblib loading and historical predictions outside this worker. Control host mount permissions and exclude concurrent writers.

The comparison helper checks exact row identities and order, token IDs and padded attention masks before comparing probabilities. It reports maximum and mean absolute difference under the fixed 0.0001 tolerance, separately from classification disagreements. Frozen CSVs contain expected probability and class evidence. The independently reviewed padded-token reference remains a separate prerequisite. Historical E11-A exceeded 0.0001 with maximum error 0.0006083846092224121 despite full classification agreement.

## Operator checks and approval checkpoint

```powershell
$ArtifactRoot = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'platform-runtime'
python -B platform/backend/scripts/stage_scientific_artifacts.py --root $ArtifactRoot status
python -B platform/backend/scripts/verify_prefix_evidence.py --root $ArtifactRoot
python -B platform/backend/tests/test_authoritative_prefix.py -v
python -B -m pytest platform/backend/tests -q -p no:cacheprovider -m 'not integration and not identity'
```

Use the existing backend test environment with synthetic loopback database and Redis settings. The native package-only probe used the Phase 4B.2 image with network disabled and no mounts. It imported PyTorch and inspected package metadata. The matching `--gpus device=0` probe failed before container startup.

Approval requires the exact offline image and dependency lock, a functional CUDA runtime, a measured batch-four resource envelope, six checkpoint-bound semantic reviews, reviewed development extraction and expected token/mask evidence, and a bounded operator-only launcher. The current commands stop at metadata and synthetic verification. A native loading or real replay command awaits review of that launcher and evidence.

## Test results

The initial foundation passed six focused tests and 130 backend tests, with 64 subtests passed and 12 service-dependent cases deselected. The fixture inventory verified all six frozen prediction files without executing inference.

## 4B.3.3-A finalization and B/C preparation

The workspace already contained the four foundation files in commit `7accc2a`. Finalization adds an extraction audit tool and hardens the existing prefix contract, evidence verifier and focused tests. No image was built and no GPU reprobe, real tokenizer load, checkpoint load or replay was performed.

### Trust and integrity checks

- The operator inventory is loaded against a separately trusted SHA-256 from operator configuration. It binds a candidate, `e12-original-v1` version and all four runtime file digests. Its reviewed input bindings must cover exactly the 323 canonical validation identities supplied from the pinned manifest. Review references are metadata. A programmatic caller can construct Python objects, so these helpers must stay behind an operator-controlled process boundary with trusted code and configuration. No API accepts evidence, inventory digests or model paths.
- Requests carry only repository, full 40-character commit ID, message and patch. The approved inventory determines complete groups of four and the final group of three. The input validation ties every message and patch digest to its identity and extraction evidence. Manifest and prediction readers reject malformed CSV widths, duplicate columns or identities, invalid status and subset, unpinned bytes and noncanonical prediction order.
- The runtime-only mount preflight checks the four approved file names and SHA-256s. The scorer checks exactly two tensor fields, CPU integer input tensors, matched dimensions, evaluation mode, model parameter device, contiguous attention masks and finite logits and scores. The future loader must create the model directly from the verified mount and keep its handle private. The current foundation has no loader or replay entry point.

### Pending six-checkpoint semantic review

Each row uses the shared CodeJIT dataset mapping and historical 0.5 decision threshold, with direct integer targets `0` and `1` passed to cross-entropy and research-positive probability exported from FP32-softmax column `1`. Each family ran the indicated mode via the shared trainer, with GraphCodeBERT selecting its backbone in the wrapper.

| Candidate `e12-original-v1` | Weights SHA-256 | Config SHA-256 | Training route |
|---|---|---|---|
| `codebert_code` | `5eab7ea54c7568e87e50682cc642b066b9116b594c1f678c1a91abbd7e22ad1d` | `b58099137c2298d91b3e5b927e740c93045d40046917a963b53158d5cbd28684` | Shared trainer, code |
| `codebert_combined` | `259646cd800367283dc3baef3b67b570653a27334d73f76d153e2954f64a9287` | `b58099137c2298d91b3e5b927e740c93045d40046917a963b53158d5cbd28684` | Shared trainer, combined |
| `codebert_message` | `1e9f9718e0f5aca5c68f223a0e7cc0a42a3c2e4f7a61d6c5773d4a0a5bc4b82c` | `b58099137c2298d91b3e5b927e740c93045d40046917a963b53158d5cbd28684` | Shared trainer, message |
| `graphcodebert_code` | `e045bb03c82c60ebf85e9c29864e10c189d44ae26c0a9bcf05eeb7667b0dc6f7` | `a4739183b428522b544fc891a84943308dd34b1bdf4ced8b08e823bf834076c7` | GraphCodeBERT wrapper, code |
| `graphcodebert_combined` | `4bb45ad25818900fcbdc54ffad2f53db67e008e1ca6f1e9d1276ca93b814aff7` | `a4739183b428522b544fc891a84943308dd34b1bdf4ced8b08e823bf834076c7` | GraphCodeBERT wrapper, combined |
| `graphcodebert_message` | `f11d3796530f94931d1b099ca7499009e78ffe87abcce4802fe949d1afbebcfe` | `a4739183b428522b544fc891a84943308dd34b1bdf4ced8b08e823bf834076c7` | GraphCodeBERT wrapper, message |

Evidence comes from the six-candidate authoritative registry and the four source blobs in `platform/inference-runtime/label-attestation.v1.json` at `d5026083bc4869c7cb9e1117de96c9f004252b8b`. All four raw Git blob fingerprints matched. `prepare_codejit_cohort.py` preserves binary source labels, `run_codejit_large_baselines.py` checks metadata against those labels, `train_codejit_codebert.py` uses the IDs in loss and scoring, and `train_codejit_graphcodebert.py` selects GraphCodeBERT and delegates to the shared trainer. The operator still needs to attest the checkpoint-to-training binding for each row. Class 0 is the dataset research-negative label and class 1 the dataset research-positive label. Neither proves safety or a real-world vulnerability. The existing single-checkpoint attestation remains pending.

### Bounded extraction audit

Run `python -B platform/backend/scripts/audit_development_extraction.py` for summary counts. Use `--details` and redirect stdout to an operator-controlled location outside Git for a record-by-record review inventory. Detailed output contains identities and fingerprints only. It is intentionally shaped differently from an approved inventory.

| Subset | Metadata-consistent pairs | Missing or inconsistent | Maximum raw patch | Maximum exact UTF-8 message | Over replay input caps |
|---|---:|---:|---:|---:|---:|
| Train | 1,263 | 0 | 14,239,326 bytes | 8,237 bytes | 2 |
| Validation | 323 | 0 | 1,860,169 bytes | 3,441 bytes | 0 |

The audit checks identity, binary metadata label, extraction status and paths, byte count, recorded patch digest and diff header. The legacy extraction metadata marks both allocations as source `train`. The frozen downstream manifest provides the actual replay allocation. It streams gzip files with a 16 MiB audit cap separate from the 2 MiB replay input cap. It hashes the historical first nonblank message field without stripping or newline normalization, and separately hashes the raw metadata bytes. Individual raw patch digests matched the extraction metadata. The audit does not establish the historical provenance of the metadata or a prior message fingerprint. Review the extraction source and evidence for each row before pinning an independently approved operator inventory.

### Runtime and native reference preparation

Evaluate the NVIDIA CUDA 12.8 runtime image families for Ubuntu 22.04 or 24.04 with a reviewed CPython 3.13.15 installation. A pinned compatible Linux Python base carrying approved CUDA user-space libraries and the cu128 wheel set is another candidate. These are build proposals pending exact digest and ABI validation. Match the recorded T4 SM 7.5 target and verify CUDA driver passthrough, cuBLAS/cuDNN resolution, glibc and CPython ABI, Rust-backed Tokenizers and Safetensors wheels, and NumPy/pandas native dependencies. The known historical versions are in the runtime matrix. Tokenizers, Safetensors, Hugging Face Hub, low-level libraries and other transitives still need exact evidence or explicitly reviewed compatibility pins.

After approval, assemble a reviewed wheelhouse with hashes, build a minimal base by digest, install offline with `--no-index --require-hashes`, and record the resulting image digest and package inventory. Run a no-mount GPU capability probe before model loading. For each approved candidate, record idle and peak CUDA allocated and reserved memory, process RSS, and wall time on representative short and longest bounded batches at FP16 batch four. Recheck headroom and the timeout before the full validation run. The subsequent operator diagnostic resolved GPU detection outside the sandbox.

For native references, run a separate operator-reviewed reference program using the independently pinned historical source statements from `src/codejit_e12_transformer_replay.py`, the exact historical `build_tokens` blob and each separately verified native tokenizer. The reference program should call historical padding and explicit mask construction directly, without importing the adapter or its batching helpers. Record the reference source digests, runtime digest, tokenizer/config digests, ordered cohort digest, identities, pre-pad IDs and post-pad IDs/masks per batch. Preserve 80 complete batches of four plus the final batch of three. Write the reference output outside runtime mounts. Require exact equality before forward execution and compare probabilities only after input parity and semantic review. Current tests use deterministic synthetic tokenizer fixtures and do not establish native parity.

### Final verification and approval state

The nine focused tests passed. The non-service-dependent backend suite reported 133 passed, 64 subtests passed and 12 deselected, with the existing Starlette/httpx warning. The hardened verifier rechecked all six prediction fingerprints and canonical validation order. Whitespace checks passed for tracked and new files. A detailed, unapproved review inventory was written outside Git.

Before native reference generation, the operator must approve the runtime image and dependencies, verify CUDA visibility and resources, and approve exact checkpoint and tokenizer fingerprints and the independently reviewed validation inputs. Before probability replay, require the separate native token reference to match and a reviewed semantic mapping for all six candidates. Runtime compatibility and replay remain unverified. Platform approval and production inference remain disabled.

## 4B.3.3-B/C preparation — 16 December 2026

The operator's isolated probe reported one visible CUDA device, the GTX 1650 Max-Q, using Docker Engine 29.7.2 in the `desktop-linux` context. The initial sandboxed attempt reached the daemon and failed in Docker's NVIDIA prestart hook with no WSL adapters. After the restart, the authorized rerun passed CUDA allocation, synchronization, FP32 multiplication and FP16 autocast multiplication, including dtype and finite-result checks. PyTorch reported compute capability 7.5, CUDA build 12.6, 3,457,469,646 free bytes at probe start, and peaks of 9,633,792 allocated bytes and 23,068,672 reserved bytes. These measurements cover the synthetic probe. Batch-four model headroom and replay parity remain unverified. Run the probe from the repository root.

```powershell
$Image = 'sha256:4caf01339dd868c2376b173d75e7a8fc2a589e477de2bf05746303db53a4f855'
Get-Content -Raw platform/inference-runtime/synthetic_cuda_probe.py |
  docker run --rm -i --pull never --network none --read-only --gpus device=0 --memory 2g --cpus 2 --pids-limit 128 --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp:rw,size=64m --entrypoint python $Image -B -
```

The `historical` launcher profile targets the recorded Tesla T4 on CUDA 12.8, Python 3.13.15, PyTorch 2.11.0+cu128, Transformers 5.16.1, NumPy 2.1.3 and pandas 2.3.3. Exact historical Tokenizers, Safetensors, Hub, driver and transitive/native package versions are missing. An operator-reviewed image ID and dependency lock are still required.

The `local` compatibility profile uses the exact diagnostic image above, with CUDA build 12.6, Python 3.10.22, torch 2.14.1+cu126, Transformers 5.18.0, NumPy 2.2.6, pandas 2.3.3, Tokenizers 0.23.2, Safetensors 0.8.0 and Hub 1.33.0. [Observed package inventory](phase-4b3-3-local-package-inventory.txt)

Both profiles use candidate-native tokenizers, FP16 autocast, batch four, highest FP32 matmul precision, the same 323 frozen reference rows and tolerance 0.0001. The local profile and the recorded historical environment have different software and devices. Compatibility requires measured resource headroom, exact token and mask parity, and the predefined numerical check. Local 4 GiB headroom under a full batch-four model load remains unverified.

### Extraction and semantic approval

Run `python -B platform/backend/scripts/audit_development_extraction.py --historical-validation` to compare only the 646 exact validation paths at extraction commit `4d2085f86155718190b771194c82fce7e30cd16b`. All 323 compressed patches match their Git blob IDs. The 323 checkout JSON files differ in raw bytes and all match the pinned blobs after a diagnostic CRLF-to-LF conversion. Preserve both observations. Use the raw checkout metadata SHA-256 in the runtime approval for this checkout. The conversion is an evidence comparison and does not alter the files or the runtime digest check. The separately computed raw patch and message digests are current observations bound to the extraction records. Operator provenance approval remains pending.

Use the six-checkpoint matrix above and the four verified source blobs at `d5026083bc4869c7cb9e1117de96c9f004252b8b` for semantic review. Verify direct dataset integer targets and column 1 with threshold 0.5 for each checkpoint. Record checkpoint-to-training evidence and any remaining uncertainty, including dataset label noise. Pin the SHA-256 of that review evidence separately from the semantic payload. A review reference records the operator decision in trusted external configuration.

### Operator-only stage commands

Set `$ArtifactRoot` to the external staged artifact root and `$EvidenceRoot` to an existing external directory dedicated to one candidate, profile and review run. Supply the SHA-256 of each independently reviewed external payload through trusted operator configuration. Keep approvals, receipts, manifests, labels and frozen predictions outside the container.

| Stage | Approved action and receipt |
|---|---|
| `capability` | Verify synthetic kernel execution and exact profile dependencies with no mounts |
| `inventory` | Recheck 323 complete canonical input bindings and all four runtime fingerprints on the host |
| `reference` | Load only the native tokenizer and construct 81 reference batches with the pinned historical builder and padding source |
| `parity` | Run adapter tokenization separately and require identical pre-pad IDs, padded IDs and attention masks |
| `checkpoint` | After semantic review, load one fingerprint-verified Safetensors checkpoint with strict loading diagnostics |
| `resources` | Measure synthetic short and long input inference at batch four, with idle CUDA memory, peak allocated and reserved memory, RSS and elapsed time |
| `replay` | Recheck exact token parity before forward execution. Compare complete ordered probabilities against the pinned CSV on the host |

The stage approval object has exactly `schema_version` (integer 1), `stage`, `candidate`, `profile` (`local` or `historical`), `image` (full SHA-256 image ID), `review_reference`, `inventory_sha256`, `semantic_sha256`, `source_sha256`, `resource_envelope` and `prior_receipts`. Use null `semantic_sha256` through parity. For checkpoint, resources and replay it pins a reviewed semantic JSON file. The prior receipt map must pin every earlier stage JSON by stage name. Each receipt must pass and bind the same candidate, profile, image, inventory, executable source digest and resource envelope. A failed run requires review before starting a new evidence directory.

The inventory JSON has exactly `candidate`, `model_version`, `artifact_sha256` (four keys prefixed with `runtime/`), `subset` (`validation`), `review_status` (`approved`) and `inputs`. Each canonical input entry contains `repo`, `commit_id`, `message_sha256`, `patch_sha256`, `extraction_evidence_sha256` (raw metadata bytes) and `review_reference`. Review every row against the audit before preparing this file. The audit output itself is unapproved. The semantic JSON has exactly `candidate`, `model_version`, `runtime_sha256` (four bare filenames), `dataset_labels` (`{"0":"research_negative_label","1":"research_positive_label"}`), `positive_column` (integer 1), `historical_threshold` (0.5), `review_reference` and `evidence_sha256`.

Run one approved stage at a time from the repository root. Use the exact SHA-256 established during operator review for `$ApprovedPolicySha256`.

```powershell
$Launcher = 'platform/backend/scripts/run_native_prefix_verification.py'
python -B $Launcher capability --candidate $Candidate --root $ArtifactRoot --evidence-root $EvidenceRoot --approval $ApprovedPolicy --approval-sha256 $ApprovedPolicySha256
python -B $Launcher inventory --candidate $Candidate --root $ArtifactRoot --evidence-root $EvidenceRoot --approval $ApprovedPolicy --approval-sha256 $ApprovedPolicySha256 --inventory $ApprovedInventory
python -B $Launcher $ApprovedNativeStage --candidate $Candidate --root $ArtifactRoot --evidence-root $EvidenceRoot --approval $ApprovedPolicy --approval-sha256 $ApprovedPolicySha256 --inventory $ApprovedInventory
python -B $Launcher $ApprovedModelStage --candidate $Candidate --root $ArtifactRoot --evidence-root $EvidenceRoot --approval $ApprovedPolicy --approval-sha256 $ApprovedPolicySha256 --inventory $ApprovedInventory --semantic $ApprovedSemantic
```

Use `reference` or `parity` for `$ApprovedNativeStage`, and `checkpoint`, `resources` or `replay` for `$ApprovedModelStage`. Each invocation uses its own reviewed policy. The worker gets the single candidate's read-only `runtime/`, pinned code and unlabeled inputs on stdin. The no-network container has memory, process, CPU and runtime bounds. No approvals were issued and no native tokenizer, model or replay stage ran in this preparation phase.

The final run passed 13 focused tests and 137 backend tests, with 64 subtests passed and 12 service-dependent tests deselected. The backend run retained the existing Starlette/httpx deprecation warning. The four new launcher tests used synthetic inputs and mocks to check the stage gate, receipt chain, pinned historical padding and strict loading arguments. The package-only capture recorded 86 installed distributions. The validation Git comparison ran read-only with a path allowlist. No scientific artifact pins, thresholds or frozen results changed.

## 4B.3.3-D/E candidate review

The first candidate is `graphcodebert_code` at `e12-original-v1`, using the `local` profile. The permanent extraction review inventory SHA-256 is `24d75faf6bb743a1ee963cd0b7a4e72236d58fc40bed6159df59b903c6680618`. All 323 rows matched the canonical allocation, the historical extraction tree and the current metadata, message and decompressed patch digests. Every row fits the transport limits. All four semantic source fingerprints matched. The unapproved external review drafts bind these results to the four authoritative runtime fingerprints.

The reference stage produces local token evidence by executing pinned historical source with the authoritative tokenizer in the approved local image. An original Kaggle token capture has not been established. The worker emits repository and full commit ID with every replay probability. The host checks the complete identity sequence and frozen CSV before comparison. The worker recomputes token and mask parity before loading the model and running replay forward passes. Passing replay requires maximum error at or below 0.0001 and zero class disagreements. Failed execution and comparison receipts are preserved at exclusive destinations and cannot advance the stage chain.

The resources stage measures two actual batch-four forwards, including a required 256-token input, with free GPU memory before and after model load and after inference, parameter count and dtypes, memory peaks, peak RSS and synchronized short and long latencies. The operator must specify positive integer `peak_reserved_bytes`, `minimum_free_bytes` and `timeout_seconds` in `resource_envelope`. The timeout is capped at 600 seconds. Acceptance checks the reserved-memory ceiling, post-inference free-memory floor, and a measured stage time plus a kernel-based replay estimate against the approved timeout. The estimate uses 81 times the slower synthetic batch and excludes full-cohort preparation overhead. The worker also has a hard subprocess timeout. The local package inventory records installed versions and remains distinct from a wheel-hash lock.

After independently reviewing the candidate inventory, complete its 323 row review references and set `review_status` to `approved` in an external reviewed copy. Set the capability policy's inventory digest to the SHA-256 of that reviewed copy, fill the stage review reference and the resource envelope, and keep `semantic_sha256` null and `prior_receipts` empty. Review and pin the resulting stage policy before invoking the launcher. The prepared executable source SHA-256 is `cda358de629b3f806aa9eaf2a71656a3a8aa173737c368cfb6e946ef7ba03b06`. Later stages require separate operator decisions and receipt pins. Keep any review copies of the reference and comparison results in the designated external directories while keeping the original stage receipts intact.

```powershell
$ArtifactRoot = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'platform-runtime'
$RunRoot = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'codejit-e12/platform-verification/graphcodebert-code-local-v20e0ntk'
$EvidenceRoot = Join-Path $RunRoot 'receipts'
$ApprovedPolicy = Join-Path $RunRoot 'approvals/capability.json'
python -B platform/backend/scripts/run_native_prefix_verification.py capability --candidate graphcodebert_code --root $ArtifactRoot --evidence-root $EvidenceRoot --approval $ApprovedPolicy --approval-sha256 $ApprovedPolicySha256
```

D/E preparation passed 15 focused tests and 139 backend regressions, including 64 passing subtests. Twelve service-dependent cases were deselected. The approval directory and stage receipts were unpopulated at the checkpoint. No D/E launcher stage ran.

## Authoritative verification checkpoint — 16 December 2026

The approved local run for `graphcodebert_code` passed capability, inventory, native reference and tokenizer parity. Parity covered 323 canonical validation identities across 63 repositories in 81 batches, with a final batch of three and zero identity, token or mask mismatches. The local image and implementation remain pinned. The reference is evidence generated locally with historical source, and historical Kaggle runtime reproduction remains unverified.

| Candidate | Capability | Inventory | Reference | Parity | Checkpoint | Resources | Replay |
|---|---|---|---|---|---|---|---|
| `graphcodebert_code` | Passed | Passed | Passed | Passed | Passed | Passed | Local numerical gate failed. H.2 Kaggle T4 development compatibility verified. |
| `graphcodebert_combined` | Passed | Passed | Passed | Passed | Passed | Passed | [Verified on Kaggle T4 session 2](phase-4b3-3-combined-session2.md) |
| `graphcodebert_message` | Passed | Passed | Passed | Passed | Passed | Passed | [Verified on Kaggle T4 session 3](phase-4b3-3-message-session3.md) |
| `codebert_code` | Passed | Passed | Passed | Passed | Passed | Passed | [Verified on Kaggle T4 session 4](phase-4b3-3-codebert-code-session4.md) |
| `codebert_combined` | Passed | Passed | Passed | Passed | Passed | Passed | [Verified on Kaggle T4 session 4](phase-4b3-3-codebert-code-session4.md) |
| `codebert_message` | Passed | Passed | Passed | Passed | Passed | Passed | [Verified on Kaggle T4 session 4](phase-4b3-3-codebert-code-session4.md) |

The H.2 result closes development compatibility for the code-only GraphCodeBERT candidate on the reviewed Kaggle T4 profile. All 323 scores matched the frozen development predictions exactly. The original local replay failure remains part of the record. [H.2 receipts and comparison procedure](phase-4b3-3-kaggle-h2-environment.md)

### Remaining candidate preparation

The table order is the execution order. The external `kaggle-t4-compatibility-v1/remaining-transformer-preparation/readiness.json` records separate draft and evidence fingerprints. Each candidate directory has an inventory draft with pending review references and evidence pinning all four original runtime files, its frozen validation CSV, the shared canonical unlabeled inputs and historical sources. All five staged runtime mounts and frozen validation files matched their authoritative pins. The validation identities and order matched the frozen 323-row allocation across 63 repositories. Frozen predictions stay on the verification host.

The native reference worker and platform batch builder already derive the mode from the candidate. The historical trainer applies the following contracts with maximum length 256. Padding remains dynamic within each group of four, including the last group of three.

| Mode | Historical construction |
| --- | --- |
| Message | BOS, up to 254 message tokens, EOS. The combined message budget does not apply. |
| Code | BOS, up to 254 patch tokens, EOS. Patch text comes from the first 32,768 raw bytes decoded with replacement. |
| Combined | BOS, message, EOS, EOS, patch, EOS. The 252 text slots start with a 64-token message budget and reserve a patch slot. Short patches can return unused capacity to the message. The same raw patch prefix applies. |

The pinned H.2 Kaggle transport verifier and orchestrator bind the first candidate and one exact manifest. The pinned historical diagnostic wrapper also binds the first candidate and passes literal mode `code` even though the original replay function supports all three modes. The host comparison loader binds the first candidate's approval and frozen evidence chain. Candidate-aware versions of these components, separately fingerprinted and reviewed, are required for the remaining replay archives. Candidate-specific semantic review and native tokenizer references are also required. The first candidate's code-only reference cannot serve as evidence for another mode or checkpoint. No remaining candidate replay archive or execution policy has been issued.

The separate candidate-aware v2 tools now implement those bindings. The first combined-input tokenizer-only reference archive and its exact unapproved policy are ready for review. The classifier checkpoint and replay stages remain gated by the returned reference, semantic review and a separate replay approval. [Candidate-aware tools and Kaggle reference cell](phase-4b3-3-candidate-replay-v2.md)

Reuse the same H.2 environment capture if a live check confirms the selected UUID, driver, stable K2 fields and K3 capability. Otherwise capture and review fresh evidence using the existing H.2 procedure. The same-session workflow is to verify candidate-specific transport bytes, run reference and parity before loading the checkpoint, run each bounded stage in a fresh process, and write each candidate to a separate output directory with its own receipt chain. A ZIP transported as `.zip.bin` keeps its byte fingerprint and can be opened by the ZIP reader at that path. Shared inputs and source bytes may be reused if their hashes are checked against each candidate manifest. Complete host comparison and review before advancing the execution order.

In the reviewed private notebook with Internet off, the following model-free cell checks whether the controls already extracted by H.2 can still be reused. It runs the live probe and synthetic capability checks without starting any candidate stage.

```python
import hashlib
import json
import runpy
from pathlib import Path

controls = Path("/kaggle/working/h2-reviewed-controls")
policy_path = controls / "execution-policy.h2.final-for-approval.json"
approved = "e83cfe3e95c16a3158bb88115007fb09f6da2362b50c2ef90e983801af547e89"
raw = policy_path.read_bytes()
if hashlib.sha256(raw).hexdigest() != approved:
    raise ValueError("H.2 policy fingerprint mismatch")
policy = json.loads(raw)
runner = controls / "kaggle_compatibility_replay.py"
probe = controls / "kaggle_environment_probe.py"
for path, pin in ((runner, policy["orchestration_sha256"]),
                  (probe, policy["environment_probe_sha256"])):
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError(f"H.2 source fingerprint mismatch: {path.name}")
api = runpy.run_path(str(runner))
policy, evidence = api["load_approval"](policy_path, approved, controls)
status = api["probe_runtime"](policy, evidence, api["child_environment"](policy["gpu_uuid"]))
print(status["driver"], status["capability"])
```

The operator approved the dataset-label interpretation for `graphcodebert_code` version `e12-original-v1`. The four semantic source blobs, the historical replay source and all four staged runtime file fingerprints were reverified. The promoted semantic payload `reviewed/semantic.json` has SHA-256 `fbb589e7de2f0c16c89eb375c054eaa98d77f2bbbb73f3a0434a231904269e8f` and pins review evidence `1a172e8f595e05945254c5426291adf0d691bae1007c91d695499f5e4ac169e9`. The approved semantics are dataset research-negative and research-positive for classes 0 and 1, respectively. Class 1 is taken from FP32 softmax column 1 with a historical threshold of 0.5. The output is a research risk score. Other candidates require individual semantic review.

The exact `drafts/checkpoint-policy.final-for-review.json` SHA-256 is `35be5f78637ec0365f6a1e92dbae9560020bd8472030edd5ae85e9fcbbc3d52f`. It binds all four passing receipts, the reviewed inventory, the promoted semantic payload, the pinned local image, the unchanged source bundle and the existing memory and timeout envelope. Only the semantic payload was promoted. The checkpoint stage awaits explicit approval of the policy fingerprint.

The capability receipt records synthetic FP32 and FP16 autocast checks on the GTX 1650 Max-Q at compute capability 7.5, with CUDA build 12.6, PyTorch 2.14.1+cu126, 3,457,469,646 free bytes at start, 9,633,792 peak allocated bytes and 23,068,672 peak reserved bytes. These observations cover the capability workload. Batch-four model memory and replay probability results are pending.

The existing checkpoint receipt reports loading success and clean checkpoint diagnostics. Parameter count and dtype are captured by the resource stage. Explicit architecture telemetry and successful native stderr are absent from the checkpoint receipt. Resource receipts sample free memory before load, after load and after inference. Replay receipts preserve ordered probability rows and the max, mean and disagreement count. Median, percentile, affected-row and development metrics can be calculated outside the worker from frozen predictions and replay evidence. Replay-specific GPU telemetry and a continuous minimum-free-memory measurement would require an explicitly reviewed executable-source change and a new approval chain.

The external run directory contains `verification-summary.checkpoint-review.json`, including six candidate status records, runtime pins, prior receipts, measurements and test results. This pass ran 15 focused tests and 139 non-service-dependent backend tests successfully, with 64 backend subtests passed and 12 cases deselected. Production inference remains disabled. Phase 4B.3.4 readiness is blocked on completion of authoritative runtime verification.

### Approved checkpoint execution

The operator approved checkpoint policy SHA-256 `35be5f78637ec0365f6a1e92dbae9560020bd8472030edd5ae85e9fcbbc3d52f`. The exact policy bytes were promoted after rechecking the semantic payload, reviewed inventory, executable source, all four runtime files and the four passing receipts. The pinned offline GPU worker loaded the original Safetensors checkpoint onto CUDA and returned `loaded: true` and `loading_diagnostics: clean`. The launcher took 32.65 seconds. The clean result required empty missing, unexpected, mismatched and error diagnostics and a two-class configuration. The worker set evaluation mode. This stage performed no forward passes. Its receipt contains no separate architecture, parameter-count, dtype or successful stderr telemetry.

The passing `receipts/checkpoint.json` SHA-256 is `5a40261949b400f2b12a0a8520b07bea017eae9d74777bcb2084ea746da28351`. The operator subsequently approved resources policy SHA-256 `86f36fa758edaaa7a34e5fdea386d39210fe8e091d6d5c8ab054db76f165fe60`, which binds all five passing receipts and the existing resource envelope.

### Approved GPU resource execution

Both synchronized batch-four forwards passed the finite-output checks on the pinned local CUDA profile. The 6-token and 256-token batches took 0.831 and 0.686 seconds respectively, with the short batch measured first. The model had 124,647,170 FP32 parameters, and inference used FP16 autocast. Free GPU memory was 3,457,469,646 bytes before loading, 2,901,724,366 bytes after loading and 2,692,009,166 bytes after inference. Peak allocated and reserved memory were 734,701,056 and 744,488,960 bytes, respectively. Peak process RSS was 1,440,512 KiB. The synthetic replay estimate was 67.31 seconds. The worker took 10.53 seconds and the launcher took 39.61 seconds. The resource gate passed under the approved envelope. The observations provide three free-memory samples and two batch timings.

The passing `receipts/resources.json` SHA-256 is `8029577481c51e4f378e4761eb66a0118df5415a670d6a8375857a7c17a3d21b`. The operator approved replay policy SHA-256 `e657eeea8072c0317cb3f13214ea6ccc918b287e4ca6573e4b991aeb8bcd43e5` for the 323-row development replay.

### Approved development replay

The local replay completed in 117.03 seconds with all 323 canonical rows across 63 repositories, 81 batches, and a final batch of three. Token and attention-mask parity and identity order passed. The numerical gate failed at the unchanged 0.0001 threshold, with 117 of 323 absolute probability differences above tolerance. Maximum, mean, median and linearly interpolated 95th-percentile differences were 0.000651896, 0.0000917540, 0.0000724494 and 0.000248784, respectively.

There were zero classification disagreements at threshold 0.5. Frozen and replay metrics were identical, with accuracy 0.671827, precision 0.726563, recall 0.567073 and F1 0.636986. The matching decisions and metrics coexist with the failed numerical gate. The local run does not establish historical runtime compatibility.

The failed `receipts/replay.json` SHA-256 is `83971c2a2e1b60b870342f8bcf7bd42eebfbe97bd0f2e694ee052114f7f314f9`. The external `replay-comparison/graphcodebert-code.comparison.json` records all 117 affected identities and score differences under SHA-256 `d16799d8fa72fe4afc8cbb9724a5c5b931e192f1f3a9f2a5e12840869dfd4648`. Replay-specific GPU telemetry remains unavailable. The remaining five candidates are blocked by the ordered verification plan. The original receipts, source fingerprints, image, scientific artifacts and tolerances were preserved. Production inference remains disabled and Phase 4B.3.4 is not ready.

## 4B.3.3-F numerical compatibility investigation

### Implementation audit

The original replay function at `2075d2b85d202d16be12375544f2853452f4ed43:src/codejit_e12_transformer_replay.py` matched SHA-256 `95fb94d81a76622cb77e6a40903db4a68baa897eed1c506571c61820a0b192af`. The four historical training and extraction source hashes, including the builder digest `ed48b8c4341f5c7dd43fdfe489995a6842e7a34f5cdadde0bd6e3a5b7c1d6b8e`, also matched their pins. The authoritative executable bundle digest remains `cda358de629b3f806aa9eaf2a71656a3a8aa173737c368cfb6e946ef7ba03b06`.

| Contract | Pinned historical replay | Platform implementation |
|---|---|---|
| Loader and config | `replay_checkpoint` uses `AutoModelForSequenceClassification`, local-only mode, Safetensors and the staged config | `native_prefix_worker.load_classifier` uses the same loader and config and explicitly rejects mismatched sizes and any missing, unexpected, mismatched or error diagnostics |
| Device, dtype and eval | Moves the loaded model to the CUDA device and calls `eval()`. No explicit parameter casting | Moves the loaded model to CUDA 0 and calls `eval()`. No explicit parameter casting. The resource receipt observed FP32 parameters |
| Inputs and positions | Native tokenizer pads to PyTorch tensors, using explicit all-one pre-pad masks. Only IDs and masks are sent to the forward call. The model derives position IDs | `token_batches` and `authoritative_prefix.prepare_batch` check exact padding and masks. The replay worker constructs CPU `torch.long` tensors and sends the same two fields to CUDA. The model derives position IDs |
| Batches and arithmetic | Canonical order and batch four. One no-grad scope covers the loop. Per-batch FP16 autocast covers forward, followed by FP32 logits and softmax column 1. Final scores become NumPy float64 for reporting | Same canonical 80 batches of four plus the final three. `score_cuda_batch` uses per-batch no-grad and FP16 autocast around forward, adds finite-logit checks, then uses FP32 softmax column 1. Ordered Python floats are retained |
| Attention backend, TF32 and determinism | The replay function leaves attention selection, TF32, FP16 reduction and determinism to model and runtime defaults. It does not set matmul precision internally | Default attention selection, explicit highest float32 matmul precision, and runtime defaults for FP16 reduction and deterministic execution. The approved diagnostic records effective flags and the model's resolved attention implementation |

The static audit confirms differences in loader validation, tensor construction and guard scope. Exact native input parity rules out observed token or mask drift in the failed run. The later unified runner at `4899ce48f7b67e7be21e4876ca6f2e77aeffbe07` (source SHA-256 `07589a19732e95b4be4e1ad01050f2a3320f39784a2b662db9abb8489f852bed`) explicitly sets highest float32 matmul precision. The diagnostic uses that setting for both arms. The unified runner did not yet exist at the earlier authoritative replay commit, so it cannot establish all flags used for the frozen predictions. Different GPU and native library versions can change execution of the same mathematical graph. The source audit alone leaves the cause unresolved.

### Preserved local error distribution

The 323 development probabilities were compared against the pinned frozen file with canonical identity and batch checks. Local minus frozen had mean `+0.00000820316`, median zero, 121 positive differences, 124 negative differences and 78 exact matches. Absolute median, mean, p95 and maximum were `0.0000724494`, `0.0000917540`, `0.000248784` and `0.000651896`. The smallest observed margin from 0.5 was `0.000503540` for frozen scores and `0.000656128` for local scores. No classification changed.

Failures appeared in 72 of 81 batches. Batches 46 and 78 had four violations each. At length 256, 116 of 310 rows exceeded tolerance, compared with one of 13 shorter rows. The smaller short-sequence group limits conclusions about length. Frozen scores in the 0.5 to 0.6 band had the highest mean absolute difference (`0.000164828`, 28 rows), and the 0.6 to 0.7 band had 23 violations in 35 rows. The overall signed distribution shows mixed directions and a small positive mean. These descriptive results establish neither calibration drift nor a causal batch effect.

### Diagnostic scope and runtime compatibility

The separate external directory `graphcodebert-code-local-numerics-v1` holds the analysis and approval policy. Analysis SHA-256 is `9ab613c2eceb0bdfcc5988153a72ba277b31d4828644f511cb2c274bbbb4085e`. The approved diagnostic policy SHA-256 is `75c2b2337d3c100dd5a343c89121c938c47ce94e9fd4db85a22acfc6aab97762`. It binds the unchanged local image, authoritative runtime files and preserved failed evidence. The three container runs use one GPU at a time. Historical A executes the pinned `replay_checkpoint` function itself, with the original token builder and a constant research-label placeholder required by its input schema. Real labels and frozen predictions remain on the host. Platform B and its repeat use the existing authoritative worker and scorer. All runs check the exact 81 input and mask batches before forward calls. The diagnostic records ordered raw probabilities and observed backend settings. No FP32 or backend search is part of this approval.

The runtime matrix above records the exact known Python, PyTorch, CUDA, Transformers, NumPy and pandas differences. Both devices report SM 7.5. Exact historical Tokenizers, Safetensors, Hugging Face Hub, native CUDA library and driver builds, wheel hashes and full transitive lock are still missing. A historical-compatible proposal remains contingent on the diagnostic. It would need a digest-pinned compatible Linux/CUDA 12.8 base, CPython 3.13 ABI, trusted cu128 and dependency wheel hashes, verified glibc, CUDA and driver compatibility, and an offline read-only single-GPU resource envelope. Package versions alone cannot establish numerical reproduction.

### Approved diagnostic result

The historical A, platform B and fresh platform repeat completed all 323 rows and checked the exact 81 padded input and mask batches at forward entry. All three ordered probability arrays have canonical SHA-256 `230f9c507ce859f4c2ea7d4ad0177585d5f146b81a0e4728515b560212282f68` and match the previously preserved local result exactly. A versus B and B versus repeat each had zero differing probabilities, zero maximum and mean error, and zero decision disagreements. This establishes exact repeatability for those executions. All three still had 117 differences above 0.0001 against the frozen Kaggle probabilities and the same maximum error of 0.000651896.

The observed first forwards resolved to `RobertaForSequenceClassification` with SDPA, FP32 parameters on CUDA 0, eval mode, gradients disabled and FP16 CUDA autocast. They received only `attention_mask` and `input_ids`. Highest matmul precision, matmul TF32 off, cuDNN TF32 on, FP16 reduced-precision reduction on and deterministic algorithms off matched across the local executions. Enabled SDPA backends are recorded as availability flags. Individual kernel dispatch was outside this diagnostic. The passive batch hook copied inputs for exact comparison and added synchronization. Treat diagnostic timings as observations of the diagnostic workload.

These results support an environment-dependent difference and show no observed scorer discrepancy under the tested local profile. The precise device, library, kernel or runtime setting responsible remains unresolved. The diagnostic does not justify a scorer change or an alternative precision or attention backend. The next controlled step is to recover the original runtime manifest and wheel provenance, review a single digest-pinned T4-compatible environment, and approve a new frozen FP16 replay chain for `graphcodebert_code`. If the environment can be reconstructed and verifies successfully, review its use across the other five candidates with separate receipts and approvals. The current local failed receipt and the remaining candidate gates are preserved.

| Diagnostic evidence | SHA-256 |
|---|---|
| `historical.json` | `41afaa705aa85f9ad25ee0aab8744712bf4bee34b59cbfebc4de74f0c892af4d` |
| `platform.json` | `f54c6a33af4726efd6bccae0577ca3c3869ffd5bc48af12192dc7c311b5a0bf9` |
| `repeat.json` | `64a87ff1485478d5007589a0cd918580c13f3a8aa43b7f1a4987a43a8a3504dd` |
| `diagnostic-comparison.json` | `80b6d562f4f17ddc91d249c2e385290386b54837fb035bbe8f07f519f589d17d` |

## 4B.3.3-G historical runtime recovery

The diagnostic policy, comparison, three execution outputs and original failed local replay receipt were rehashed against their published pins. Each execution output retained the canonical prediction digest `230f9c507ce859f4c2ea7d4ad0177585d5f146b81a0e4728515b560212282f68`. No receipts or authoritative executable sources changed.

### Recovered environment and source evidence

The original authoritative checkpoint registry pins its environment snapshot. Exact raw Git blob SHA-256s below preserve the run boundaries rather than treating all development evidence as one runtime.

| Development evidence path | SHA-256 | Scope |
|---|---|---|
| `reports/codejit_e12c_original_checkpoint_verification/20261213T084446409150Z/environment.json` | `cdb9d0f3ce9683ce23227421308206292c091ef003f9495adb9ea9557d6d39dc` | Original authoritative checkpoint verification, recorded in `2075d2b85d202d16be12375544f2853452f4ed43` |
| `reports/codejit_e12c_transformer_replay/20261213T072839629017Z/environment.json` | `80cbd109b3b4223e819e6e2aa24161ba292deed7fa8e698467176e5870eb084c` | Earlier three-checkpoint development replay at `0c03865f19675474d15a8cdc80f58f0d7843af81` |
| `reports/codejit_e12c_recovered_replay/20261213T074406706698Z/environment.json` | `80cbd109b3b4223e819e6e2aa24161ba292deed7fa8e698467176e5870eb084c` | Earlier recovered development replay at `e9a862af54c76e93cd3d3a016d9edab54da649ef` |
| `reports/codejit_e12c_verification/environment.json` | `d91652c8ac0b334b9e91965d870cbb89a0dae32b726b52c1869d813e9e95391f` | Development verification summary |
| `reports/codejit_e12_unified_development_replay/20261213T092836339616Z/verification.json` | `473b5bb1a2e412ad789037bdca01c11db1571f40965a463c1b6854dcdd2a7904` | Later unified development parity |
| `reports/codejit_e12_final_preparation/20261213T092746318016Z/runtime.json` | `d6ed0cf90b3e3a1ea25fece94ae6115885e3d64d4a5057f6e09d04804e652fc3` | Later runtime record at `4899ce48f7b67e7be21e4876ca6f2e77aeffbe07` |
| `reports/codejit_e12_final_preparation/20261213T092746318016Z/dependency_inventory.json` | `5c868e48d820211c852d4d7b0ffd54aab56558bfae40da617b2f8aa0d32c8c9d` | Source paths, sizes and hashes. Package versions and wheels are outside its scope |
| `reports/codejit_e12_frozen_protocol/protocol.json` | `f2b828517605616944c2ca4540675f10f969b872e2775eb1c825d98341d6b3bb` | Runtime and artifact metadata only, at `910d6ffc0245d8c29d1e3d393b1eb231d3142712` |
| External `codejit-e07/backup_manifest.json` | `34cbabc4d1be9294edd2356aba8887ce019ae68770d18b47bc0dcb7686fc5cf4` | Checkpoint archive metadata |

No tracked Kaggle notebook exports or replay log files matched the enumerated paths and file patterns. A central-directory metadata search of the two named checkpoint and development archives found no notebook, environment, requirements, wheel or runtime inventory member. Independent evaluation artifacts were outside the search.

| Evidence class | Values |
|---|---|
| Historically verified against the original registry-pinned receipt | CPython 3.13.15 built with GCC 13.3.0, Linux kernel `6.18.55+`, x86-64, glibc 2.39, torch 2.11.0+cu128, CUDA build 12.8, Transformers 5.16.1, NumPy 2.1.3, pandas 2.3.3, Tesla T4 and two visible devices. The registry pins FP16 autocast, batch four, 256-token cap, 32,768-byte patch prefix, message budget 64, threshold 0.5 and tolerance 0.0001. The pinned function applies FP32 softmax |
| Recorded but incompletely verified for the authoritative run | Earlier replay snapshots record Tokenizers 0.23.1, Safetensors 0.8.0, CUDA device 0, highest FP32 matmul precision, `cudnn_deterministic=true` and `cudnn_benchmark=false`. The later runtime records also corroborate highest precision. These fields are absent from the original registry-pinned receipt. SM 7.5 is the recorded T4 target. Exact Python SOABI is absent even though the interpreter version and platform are known |
| Missing | Linux distribution and base image digest, Kaggle image identity, exact Python SOABI, NVIDIA driver, Hugging Face Hub version, CUDA user-space builds including cuBLAS and cuDNN, full transitive dependency lock and trusted historical wheel hashes. The historical attention implementation, selected kernels, TF32, FP16 reduced-precision reduction and global deterministic algorithm flags are unrecorded |
| Proposed compatibility dependencies | One digest-pinned Linux image with reviewed glibc and native ABI, CPython 3.13.15 with matching extension ABI, CUDA 12.8 and torch 2.11.0+cu128, recorded package pins, and a separately reviewed hash-locked wheelhouse. Pin Tokenizers and Safetensors as compatibility choices if exact authoritative-run versions remain unavailable |

### Kaggle eligibility and private package

Run the [standalone inspection cell](../inference-runtime/kaggle_environment_probe.py) first in a fresh Kaggle Tesla T4 session. It imports the installed PyTorch and reports the platform, ABI, devices, driver, current free GPU memory, CUDA/cuDNN build and backend flags, and the complete installed distribution inventory. It uses no model weights or datasets. The returned output is needed before declaring the session suitable or drafting an execution policy.

The external path `historical-runtime-recovery-v1/graphcodebert-code-private-package.manifest.json` contains 20 prospective file paths, exact byte lengths and per-file SHA-256s. Its SHA-256 is `ea70f44d3a5bd1c9e55c6e92c1facf9035ea649121bc212666bf7a1b74f2f6a9`. Payload size is 517,551,214 bytes, including 502,172,602 runtime bytes and 14,056,199 bytes of canonical unlabeled inputs. The inputs have SHA-256 `963dd68d1751329d3fc51a2780e778d5b751ef72107577bf92fdb9519fc3d49a`. The manifest adds 4,196 bytes for an exact uncompressed total of 517,555,410 bytes. No transport archive was built. Inputs were fingerprinted in memory and no model or input package was materialized or uploaded.

The manifest includes the four original runtime files, pinned historical and current scoring sources, reviewed input and semantic bindings, and token/mask reference. Frozen probabilities and labels stay on the trusted verification host. After reviewing a suitable session, approve an exact private package and execution policy, select one T4 before importing PyTorch in the replay process, and bind the reviewed Kaggle filesystem mapping to the runtime pins. Preserve the 323 canonical rows, 80 full batches and final batch of three. Run historical and platform FP16 paths once under that environment and export ordered scores and resource evidence to the host for comparison. Exact token and mask agreement, maximum absolute difference at most 0.0001, and zero classification disagreements are required. Any pass applies to that reviewed environment only.

### Docker feasibility and parallel work

The Kaggle probe is the first compatibility check. An exact historical Docker rebuild remains blocked on missing image, native dependency and wheel provenance. Evaluate one digest-pinned Linux/CUDA 12.8 candidate only after the manifest review, with the known pins and separately reviewed compatibility versions, a compatible driver and T4, trusted binary wheels, offline `--no-index --require-hashes` installation, read-only mounts, no network and bounded CPU, memory and execution time. The candidate needs a capability test and new replay evidence. No base image digest or wheel hashes have been assumed.

Background-job contracts, model routing interfaces, tenant isolation, audit logging, dashboard unavailable states, CI/CD integration and Kubernetes manifests with disabled providers can continue independently. Conventional baseline and structural verification remain separately gated. The other five authoritative transformers remain unverified, and production inference remains disabled.
