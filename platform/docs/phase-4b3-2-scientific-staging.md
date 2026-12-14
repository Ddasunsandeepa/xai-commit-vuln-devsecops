# Phase 4B.3.2 scientific artifact staging

The operator CLI and discovery registry are implemented. Before staging, the read-only preflight found the original archive at the approved source, with the expected outer size of 3,013,591,914 bytes. Its central directory had 44 entries and all 36 expected bundle members at their pinned sizes. The operator subsequently staged all six original transformer bundles and the frozen window-aware calibrator.

The catalog reads exact Git blobs for the authoritative checkpoint registry, matched baseline registry, frozen calibrator, runtime and development protocol. It checks their expected SHA256s before parsing. It exposes six original transformers, three fitted baseline pipelines and one calibrator through an operator-only extension of the platform registry architecture. The public HTTP catalog and provider remain disabled for inference. Staged availability and integrity are derived from the exact artifact files and receipt. Runtime compatibility, development replay and platform approval are separate fields. Phase 4B.3.2 has no operation that can promote them.

## External directory layout

```text
<external-root>/
  transformers/<candidate>/e12-original-v1/
    runtime/            # config, safetensors, tokenizer, tokenizer config
    development/        # frozen validation predictions and historical results
    provenance/receipt.json
  pipelines/<candidate>/e12-matched-v1/
    runtime/            # exact fitted pipeline bytes, never deserialized here
    provenance/receipt.json
  calibration/window_aware/e12-frozen-v1/
    runtime/calibrator_parameters.json
    provenance/receipt.json
  compatibility/       # reserved for separately verified runtime evidence
```

A later worker should receive only the relevant `runtime/` subdirectory. The compatibility profiles currently come from the pinned registry and `status`, with no compatibility attestation published. Receipts contain artifact identities, sizes, digests and portable source references. The root must be absolute, operator-controlled and outside the repository. The launcher rejects redirects and regular-file mismatches using the existing recovery helpers. ZIP member names, metadata types and membership are checked before reading any member. Eight named ancillary members in the original ZIP are accepted at preflight and never extracted.

Publications use an exclusive per-version lock, a sibling temporary directory, bounded streaming and a same-filesystem directory rename. Each candidate is individually atomic, so earlier verified candidates may remain published if a later candidate fails. Exact existing publications are rehashed and left intact. Redirects, different bytes, extra entries and receipt conflicts block publication. The root and source files must have trusted permissions and quiescent backing storage. The lock coordinates this tool's writers. A forced process termination can leave a lock or temporary directory for the operator to inspect before cleanup. Rename visibility and crash durability are filesystem-dependent.

The calibrator is copied from the pinned Git blob unchanged after schema validation. Its exact feature-source binding establishes the order `clipped_score_logit`, then `log1p_actual_windows`. Both features use their saved means and positive scales. The parameters represent two features, one binary logistic output, class order `[0, 1]` and research threshold 0.5. The three original fitted pipelines remain missing at the locations covered by the prior reconciliation. The baseline command reports a missing explicit source individually. Transformer staging has no baseline dependency.

## Approved staging and operator commands

Source archive `D:\Final-Year-Project\research-artifacts\codejit-e07\codejit_e07_checkpoints_backup.zip`.
Expected SHA256 `5af5887bc6d709e28e6e91a7e8c178a1d2f19e93b9442958341289c9760ffed5`.

Artifact root `D:\Final-Year-Project\research-artifacts\platform-runtime`. The measured free space at preflight was 41,705,152,512 bytes. The six outputs need 3,013,256,653 bytes of payload and a 65,536-byte reserve per publication, for 3,013,649,869 bytes before filesystem overhead. Allow at least **3.1 GB free** for a fresh transformer staging run. The archive is streamed in place, and the CLI publishes one candidate at a time.

| Destination under the artifact root | Payload bytes |
|---|---:|
| `transformers/codebert_message/e12-original-v1` | 502,209,620 |
| `transformers/codebert_code/e12-original-v1` | 502,208,640 |
| `transformers/codebert_combined/e12-original-v1` | 502,209,989 |
| `transformers/graphcodebert_message/e12-original-v1` | 502,209,707 |
| `transformers/graphcodebert_code/e12-original-v1` | 502,208,680 |
| `transformers/graphcodebert_combined/e12-original-v1` | 502,210,017 |

Run `status` to verify the receipts and staged bytes. The write commands below document the staging procedure. Baseline staging awaits recovery of the authoritative bytes and approval of their exact source paths.

```powershell
$ArtifactRoot = 'D:\Final-Year-Project\research-artifacts\platform-runtime'
$OriginalArchive = 'D:\Final-Year-Project\research-artifacts\codejit-e07\codejit_e07_checkpoints_backup.zip'
$StagingCli = 'platform/backend/scripts/stage_scientific_artifacts.py'
python -B $StagingCli --root $ArtifactRoot status

python -B $StagingCli --root $ArtifactRoot transformers --archive $OriginalArchive `
  --candidate codebert_message --candidate codebert_code --candidate codebert_combined `
  --candidate graphcodebert_message --candidate graphcodebert_code --candidate graphcodebert_combined
python -B $StagingCli --root $ArtifactRoot calibrator
# Repeat for each recovered fitted pipeline, using its exact candidate and source filename.
python -B $StagingCli --root $ArtifactRoot baseline --candidate tfidf_lr_code --source $ApprovedCodePipeline
python -B $StagingCli --root $ArtifactRoot status
```

The calibrator command sources 911 bytes from commit `823f161079579a67733cd90044b39ce948fc0169` at `reports/codejit_e12c_final_calibrator/20261213T085729933889Z/calibrator_parameters.json`. It publishes to `calibration/window_aware/e12-frozen-v1`. Baseline source paths are unknown. Each recovered `tfidf_lr_<mode>.joblib` publishes to `pipelines/tfidf_lr_<mode>/e12-matched-v1`.

## Finalization evidence — 15 December 2026

The operator reported `staged_verified` on initial publication and `already_verified` on repeat execution for all six transformers and the calibrator. This records publication and idempotency evidence separately from the read-only integrity check. Runtime compatibility and platform development replay remain unverified. Platform approval and production inference remain disabled.

The final `status` check revalidated the receipts and on-disk bytes for all seven publications and reported `staged / verified` for each. It reported `missing / unverified` for all three baselines. The initial sandboxed check hit Windows access denials on the external directories. The authorized read-only rerun completed successfully.

The three fitted TF-IDF logistic regression pipelines remain missing. The operator reported that the earlier Kaggle R32 baseline backup fingerprints differ for all three candidates from the final baseline registry pinned at `823f161079579a67733cd90044b39ce948fc0169`. The cause of the discrepancy is unresolved. The final fingerprints remain authoritative. Recovery requires original matching pipeline bytes or additional provenance evidence for review.

Git tree metadata confirmed the independent evaluation subtree in `eccd0c7b44472d25471c1356a285e8a6ab71d06a`. Its tree object `ee281d03ff7df491bd52bc6967cdced3d26a06de` also matches the subtree in the pre-finalization `dev` HEAD. The check used only tree paths and object IDs.

## Phase 4B.3.3 development verification policy

1. Approve staging and verify its receipts. Recover the fitted baseline bytes independently. Await semantic label review and explicit authorization of development-only fixtures and the isolated runtime.
2. Require exact train/validation manifest fingerprints from `status`, the historical 1,263/323 row and 326/63 repository counts, a repository-disjoint validation allocation, exact candidate prediction fingerprints and individually reviewed extraction provenance. Bind each commit to raw patch bytes and independently approved extraction evidence. Keep labeled evidence outside runtime mounts. The independent allocation is out of scope.
3. Require exact native tokenizer IDs, special tokens, padding and masks before numerical comparison. Historical prefix scoring uses 32,768 patch bytes, up to 256 sequence tokens, a 64-token message budget, CUDA FP16 autocast and batch four. Structural scoring uses full-patch native tokens, 254-token windows, stride 222, budget eight, max aggregation and CUDA FP32 batch four. Verify selection identities, coverage and aggregation against the frozen development evidence.
4. Lock and approve the recorded CUDA runtime and dependencies, explicitly verify the actual GPU and native library compatibility, and approve any CPU profile separately. The Phase 4B.2 CPU or CUDA FP32 batch-one diagnostic provides no evidence for these profiles. Keep the historical 0.0001 numerical criterion for its recorded prefix and structural aggregate contracts. Predeclare any additional baseline, calibration, CPU or intermediate-score criterion and report classification disagreements separately. Historical E11-A numerical failure remains preserved.
5. Implement the narrow unlabeled adapter only after these gates. Keep production inference disabled pending separate application approval.

## Scope and files

The implementation touched `platform/backend/app/intelligence/registry.py`, and added `platform/backend/app/intelligence/scientific_registry.py`, `platform/backend/scripts/stage_scientific_artifacts.py`, `platform/backend/tests/test_scientific_staging.py` and this report. Finalization performed read-only scientific artifact checks. Independent evaluation contents, frozen protocols, model fingerprints, calibration parameters and evaluation results were untouched.

## Verification results

- `python -B platform/backend/tests/test_scientific_staging.py -v` passed all 12 focused tests.
- `python -B -m pytest platform/backend/tests -q -p no:cacheprovider -m 'not integration and not identity'` passed 124 tests and 58 subtests, with 12 service-dependent cases deselected and one existing Starlette/httpx deprecation warning. This used the existing temporary backend environment, canonical temporary-directory paths and synthetic loopback database and Redis configuration.
- `git diff --check` passed for the Phase 4B.3.2 changes.
