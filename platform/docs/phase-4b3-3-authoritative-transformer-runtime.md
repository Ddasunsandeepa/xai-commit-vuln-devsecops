# Phase 4B.3.3 authoritative transformer runtime foundation

**State on 15 December 2026:** artifact and development evidence verified, operator approval pending. No real tokenizer or checkpoint was loaded for this phase, and no replay or inference was executed. Production inference and platform approval remain disabled.

## Artifact and fixture evidence

The existing read-only staging status verified all ten receipts and raw artifact fingerprints. The historical prefix foundation recognizes the six `e12-original-v1` transformers only. The conventional pipelines and calibrator remain staged for their separate workflows.

| Development evidence | Verification |
|---|---|
| Train manifest | 1,263 commits, 326 repositories, SHA-256 `22fe1a4a193865c47ab1276752d82f4c4b7ca65c9128882a363df938be124981` |
| Validation manifest | 323 commits, 63 repositories, SHA-256 `1e284c9c6647b615fce51a9bb33a9da7112edf0fca33bdbb72d866e818ab15c1` |
| Manifest source | Exact Git blobs at `2ee92b85d36a9af93e3d061a9195fa261526fd1c`. Zero repository overlap |
| Frozen predictions | Six staged CSVs, 323 rows each. Exact size and hash matched the authoritative registry. All match validation identity, labels and canonical repository/commit order. Historical class decisions match threshold 0.5 |
| Extraction records | Git tree lists both a compressed patch and metadata file for 1,263 train and 323 validation identities. No extraction record contents were opened |
| Native input reference | Reviewed token IDs, dynamic padding and mask references for the six historical profiles are still needed |

Extracted patch lengths and tree presence alone do not establish raw patch provenance. Before fixtures are approved, an operator must review the source revision and extraction procedure, verify each raw patch and message digest, and bind those values to the repository, commit, and extraction evidence digest. Keep the manifests, labels, historical predictions and evidence on the verification side of the runtime boundary. Only approved unlabeled message/patch inputs and the candidate identity should cross it. No independent evaluation contents were consulted.

## Semantic labels

The Phase 4B.2 attestation remains pending and is bound only to the original GraphCodeBERT code-only diagnostic. Shared CodeBERT training sends binary dataset IDs to cross-entropy and exports score column 1. The GraphCodeBERT wrapper selects its checkpoint family and delegates to the shared trainer. Review the four pinned source blobs listed in the existing label attestation, bind review to the weight and config digests of each candidate, and confirm the historical positive column before presenting any score as a positive-label probability. These are dataset-defined research labels and carry no verified real-world vulnerability classification.

## Runtime matrix

| Environment | Evidence | Historical prefix eligibility |
|---|---|---|
| Historical Tesla T4 | Recorded Python 3.13.15, torch 2.11.0+cu128, CUDA 12.8, Transformers 5.16.1, NumPy 2.1.3 and pandas 2.3.3. CUDA FP16 autocast, batch four | Historical reference profile |
| Local Windows | Python 3.12.10. Host package inventory showed pip only. Windows currently reports Intel UHD. The GTX 1650 Max-Q, 4 GiB, compute capability 7.5 was observed in Phase 4B.2. Current NVIDIA visibility and available VRAM could not be verified | Blocked. Host NVIDIA query was denied and the Docker GPU probe failed with no WSL adapters |
| Phase 4B.2 diagnostic image | Image `sha256:4caf01339dd868c2376b173d75e7a8fc2a589e477de2bf05746303db53a4f855`, Python 3.10.22, torch 2.14.1+cu126, CUDA build 12.6, Transformers 5.18.0, Tokenizers 0.23.2, Safetensors 0.8.0, NumPy 2.2.6, pandas 2.3.3. Docker Engine 29.7.2. Package check passed | Previous FP32 batch-one synthetic smoke only. Different library versions and current CUDA probe failed |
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

All six focused tests passed. They cover all candidate and mode combinations, message allocation, UTF-8 byte-boundary replacement, padding and masks, source and input tamper rejection, ordered probability comparison, and the unavailable result. The backend regression suite reported 130 passed, 64 subtests passed and 12 service-dependent cases deselected, with one existing Starlette/httpx deprecation warning. The fixture inventory verified all six frozen prediction files without executing inference.
