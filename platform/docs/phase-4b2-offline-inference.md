# Phase 4B.2 authentic checkpoint and offline inference

The staged `codejit-graphcodebert-code@research-v3-29d1307` passed exact raw-byte verification and synthetic batch-one FP32 inference on CPU and CUDA. The API, provider and production scan gates retain their existing disabled behavior. Semantic label review, development replay and deployment approval are pending.

## Evidence and label review

- The historical E11-A summary at Git commit `9f32ad87911e008cede80f1e5f1ee015697efb3a` records all four digests. Host hashing verified the four original recovered files. Both container executions independently verified the staged files before loading. The weight header contains 201 tensors and both native loads passed the key checks, returning two outputs and 124,647,170 parameters.
- The v1 tokenizer digests describe Windows snapshots with 250,356 and 17 CRLF sequences. The raw v1 snapshots matched their recorded hashes. For both files, changing CRLF to LF in memory reproduced the staged bytes and parsed JSON agreed. The v2 file records both sets of fingerprints. The runtime requires the historical raw-byte values and never normalizes checkpoint content. The operator reported an archive digest of `5af5887bc6d709e28e6e91a7e8c178a1d2f19e93b9442958341289c9760ffed5`. This phase verified the recovered files directly and did not reopen the archive.
- At `d5026083bc4869c7cb9e1117de96c9f004252b8b`, `prepare_codejit_cohort.py` imports and preserves binary source labels. The training path passes those IDs to cross-entropy and evaluates softmax column 1, with the GraphCodeBERT wrapper delegating to the common trainer. Thus 0 and 1 represent research negative and positive labels for the CodeJIT target. The cohort source identifies noise in SZZ-derived labels. The label IDs carry no proof that a commit is safe or vulnerable. The pending attestation records exact Git blob SHA256s and checkpoint bindings. A reviewer must validate the evidence and record their identity and review reference in the trusted runtime bundle before changing its state to approved.

Human review uses the following exact Git blobs at `d5026083bc4869c7cb9e1117de96c9f004252b8b`. The v2 policy and the attestation each record their raw blob SHA256s.

| Source | Review |
|---|---|
| `src/prepare_codejit_cohort.py` | Source label aliases, binary filtering and preservation, SZZ-derived label limitations |
| `src/run_codejit_large_baselines.py` | Manifest label validation and equality with the extraction metadata label |
| `src/train_codejit_graphcodebert.py` | Fixed GraphCodeBERT model and delegation to the shared training entry point |
| `src/train_codejit_codebert.py` | Manifest IDs in the training and validation tensors, cross-entropy targets, and column 1 in validation scoring and exports |

The loader validates identity, checkpoint bindings, label semantics and source pins against a separate bundled provenance policy. Approval depends on the trusted operator controlling that read-only policy bundle and recording an independently reviewed reference. Reviewer fields are metadata, without signature or identity verification. No API input can supply an attestation or replay approval. The bundled attestation remains pending.

## Isolation and preprocessing

The operator-only runner uses the existing recovery path and SHA256 checks, an exact four-file layout, explicit RoBERTa classes and local safetensors. It rejects loading-key discrepancies, invalid dimensions and non-finite or malformed outputs. It reports class-index scores, bytes and tokens selected, truncation, duration and approval state. A process can reuse one model for sequential batch-one calls. The diagnostic launcher binds only runtime code, recovery helpers and the checkpoint as read-only, denies networking and applies process, CPU and host-memory limits. Use a trusted operator-controlled checkpoint mount whose backing files have no concurrent writers.

The prefix uses the first 32,768 bytes decoded as UTF-8 with replacement. The tokenizer adds no special tokens. The runtime retains up to 254 IDs, wraps them in BOS 0 and EOS 2, and dynamically pads on the right with PAD 1 and an attention mask. Coverage reports `raw_patch_bytes` for the original byte count, `selected_patch_bytes` for the prefix, `prefix_token_count` for all tokens within that prefix, `selected_token_count` for model content tokens and `model_input_tokens` for the unpadded sequence including BOS and EOS. `raw_token_count` remains an alias for `prefix_token_count`. `byte_truncated` describes the prefix cap and `token_truncated` describes the content-token cap. The diagnostic tokenizes only the selected prefix.

The lightweight parity test uses a tokenizer double. The optional native check streams two pinned historical Git blobs to the isolated CPU container and verifies their raw SHA256s before executing the byte-selection statement, token builder and collate function. Both paths use the same authentic tokenizer with Transformers 5.18.0 and Tokenizers 0.23.2. The native run matched decoded prefixes, exact IDs, BOS and EOS, both truncation flags, padded IDs and attention masks for eight fixtures. Two fixtures hit the byte cap, three hit the token cap and the two batches padded to shapes `[4, 15]` and `[8, 256]`. The fixtures cover malformed and boundary-split UTF-8. This establishes same-runtime preprocessing parity. Cross-version tokenizer reproducibility with Kaggle remains unverified.

The launcher checks the checkpoint layout and rejects redirected mount sources and trusted files before invoking Docker. Recovery helpers check path components and use no-follow and descriptor identity checks where supported. The image is selected by ID with pulling disabled. The container has no network, a read-only root, scoped read-only mounts, dropped capabilities, no-new-privileges, and bounded temporary storage, host RAM, CPU and process count. The CUDA smoke job exposes one GPU. The operator must control the checkout, image, Docker daemon and backing files, including the evidence output directory, and exclude concurrent writers. Docker read-only mounts limit container writes. They do not freeze files on the host or defend against a privileged host modifying mounts between verification and loading.

## Runtime and observed runs

Diagnostic image `sha256:4caf01339dd868c2376b173d75e7a8fc2a589e477de2bf05746303db53a4f855`, `linux/amd64`. The runs reported Python 3.10.22, PyTorch 2.14.1+cu126, Transformers 5.18.0, Safetensors 0.8.0, Tokenizers 0.23.2, NumPy 2.2.6, Hugging Face Hub 1.33.0 and CUDA build 12.6. The CUDA device was an NVIDIA GTX 1650 Max-Q with 4 GiB. A fresh `pip check` found no broken requirements. The full operator dependency inventory is retained externally as `docker-inference-requirements.txt`, SHA256 `f2331c17c2018a9b50c2a5c1ec9ad355fe20be9a42d05d2607f3e442a0fb6feb`. The diagnostic environment differs from E11 and the original training environment remains incompletely documented. A production dependency lock needs platform-specific wheel hashes, an approved source and an image supply-chain review.

| Fresh run | Exit | Class 1 score | Inference ms | Peak PyTorch GPU allocation |
|---|---:|---:|---:|---:|
| CPU | 0 | 0.5191758871078491 | 3982.83 | — |
| CUDA | 0 | 0.5191759467124939 | 602.77 | 487.15 MiB |

Both selected 151 of 151 bytes and 69 of 69 content tokens, producing 71 model input IDs. Scores matched the operator's saved smoke results. These synthetic values establish loadability and forward execution. They provide neither accuracy estimates nor calibrated probabilities or benchmark timings.

The Python launcher reran both devices with exit code 0 and the same class scores. CPU and CUDA elapsed times on that invocation were 8227.83 ms and 1269.33 ms respectively.

The final hardening rerun also exited 0 for native parity, CPU inference and CUDA inference. Both scores were unchanged. CPU took 4205.15 ms and CUDA took 880.23 ms, with 487.15 MiB peak PyTorch GPU allocation.

From the repository root, point the launcher at an existing approved staged checkpoint.

```powershell
$Checkpoint = 'platform/.recovery-staging/recovery-0c213a11ee2a459abeb7326c6ddc4987'
python -B platform/inference-runtime/smoke.py --checkpoint $Checkpoint --device cpu
python -B platform/inference-runtime/smoke.py --checkpoint $Checkpoint --device cuda
python -B platform/inference-runtime/smoke.py --checkpoint $Checkpoint --tokenizer-parity
python -B platform/backend/tests/test_offline_inference.py -v
$env:VULNINTEL_DATABASE_URL = 'postgresql+psycopg://test:test@127.0.0.1:1/test'
$env:VULNINTEL_REDIS_URL = 'redis://127.0.0.1:1/0'
python -B -m pytest platform/backend/tests -p no:cacheprovider -m 'not integration and not identity'
```

The backend command uses a separate environment installed from the existing backend lock. The service-dependent PostgreSQL, Redis and Keycloak tests require a provisioned integration environment.

All nine focused tests passed. The backend regression run finished with 96 passed and 12 service-dependent tests deselected. The request-redaction test retains its mock database and no-call assertion. Its existing client fixture clears dependency overrides during teardown.

## Replay and next review

`replay.py` exposes a callable for a separately authorized isolated operator job. The approved policy pins absolute paths and SHA256s for the frozen E11 validation manifest and historical predictions, the patch bundle and a separate fixture-provenance manifest. The patch bundle has `cohort: "development_validation"` and `records` with `repo`, `commit_id` and `patch_base64`. The provenance manifest has `schema_version: "1"`, the same cohort, `validation_manifest_sha256`, `extraction_review_reference` and `records` with `repo`, `commit_id`, `patch_sha256` and `extraction_evidence_sha256`.

The operator must separately review how validation-only patches are extracted, how extraction evidence is retained, and how the manifest was constructed. Start from the frozen validation manifest and an independently approved historical extraction source. Record the source revision or archive identity, extraction tool and options, and the exact raw patch digest for each commit. Have the reviewer check that record before constructing and pinning the replay bundle. Historical per-patch digests have not been independently established in this phase. A hash calculated from the patch bundle itself establishes consistency only. The external review reference and evidence digests bind the operator-approved extraction record. Before inference, the harness verifies all file digests, the frozen 323-commit/63-repository allocation, the historical `validation` subset and valid-patch flags, exact identities and every raw patch digest. Existing caps are 2 MiB per decoded patch and 32 MiB for the encoded bundle. Whether the full approved development allocation fits remains unverified. Exceeding a cap requires separate review of the bounded fixture format.

The same trusted job policy binds the exact model, checkpoint hashes, four fixture hashes, runtime inventory and operator image ID, device, FP32 precision and batch size one to a predeclared numerical review reference. The harness enforces `0.0001` for E11 comparison. A different scientific criterion requires a separately reviewed experiment. The aggregate result is returned to the caller. Per-commit candidate and historical scores and signed and absolute differences go only to a new JSON file at the reviewed external output path. The output contains commit identities and needs operator-controlled storage. It excludes patch content and uses exclusive creation.

Numerical acceptance and classification agreement are reported separately at historical thresholds 0.50 and 0.24. The deployment threshold is null. E11-A achieved 100% historical classification agreement at its baseline threshold, while its maximum score difference of 0.0006083846092224121 exceeded its predeclared 0.0001 tolerance. Batch-one FP32 in this image is a separate runtime observation. No development replay or sealed allocation access occurred in this phase.

The next phase requires a recorded human label review, separate approval of the exact development fixture files and tolerance, and a reproducible dependency lock. Platform execution requires a separate approval after replay and worker security validation.
