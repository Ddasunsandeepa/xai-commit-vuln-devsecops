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

The calibrator is copied from the pinned Git blob unchanged after schema validation. Its exact feature-source binding establishes the order `clipped_score_logit`, then `log1p_actual_windows`. Both features use their saved means and positive scales. The parameters represent two features, one binary logistic output, class order `[0, 1]` and research threshold 0.5. Transformer staging has no baseline dependency.

## Approved staging and operator commands

Source archive `codejit-e07/codejit_e07_checkpoints_backup.zip` under the operator's research artifact directory.
Expected SHA256 `5af5887bc6d709e28e6e91a7e8c178a1d2f19e93b9442958341289c9760ffed5`.

The external artifact root is the `platform-runtime` directory. The six transformer outputs need 3,013,256,653 bytes of payload and a 65,536-byte reserve per publication, for 3,013,649,869 bytes before filesystem overhead. Allow at least **3.1 GB free** for a fresh transformer staging run. The archive is streamed in place, and the CLI publishes one candidate at a time.

| Destination under the artifact root | Payload bytes |
|---|---:|
| `transformers/codebert_message/e12-original-v1` | 502,209,620 |
| `transformers/codebert_code/e12-original-v1` | 502,208,640 |
| `transformers/codebert_combined/e12-original-v1` | 502,209,989 |
| `transformers/graphcodebert_message/e12-original-v1` | 502,209,707 |
| `transformers/graphcodebert_code/e12-original-v1` | 502,208,680 |
| `transformers/graphcodebert_combined/e12-original-v1` | 502,210,017 |

Run `status` to verify the receipts and staged bytes. Set `RESEARCH_ARTIFACT_ROOT` to the absolute path of the operator-controlled research artifact directory before using these commands.

```powershell
$ArtifactRoot = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'platform-runtime'
$OriginalArchive = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'codejit-e07/codejit_e07_checkpoints_backup.zip'
$StagingCli = 'platform/backend/scripts/stage_scientific_artifacts.py'
python -B $StagingCli --root $ArtifactRoot status

python -B $StagingCli --root $ArtifactRoot transformers --archive $OriginalArchive `
  --candidate codebert_message --candidate codebert_code --candidate codebert_combined `
  --candidate graphcodebert_message --candidate graphcodebert_code --candidate graphcodebert_combined
python -B $StagingCli --root $ArtifactRoot calibrator
$BaselineRecovery = Join-Path $env:RESEARCH_ARTIFACT_ROOT 'codejit-e12/r75-authoritative-baseline-recovery'
foreach ($Mode in 'message', 'code', 'combined') {
  $Candidate = "tfidf_lr_$Mode"
  $Source = Join-Path $BaselineRecovery "$Candidate.joblib"
  python -B $StagingCli --root $ArtifactRoot baseline --candidate $Candidate --source $Source
  if ($LASTEXITCODE) { throw "Baseline staging failed for $Candidate" }
}
python -B $StagingCli --root $ArtifactRoot status
```

The calibrator command sources 911 bytes from commit `823f161079579a67733cd90044b39ce948fc0169` at `reports/codejit_e12c_final_calibrator/20261213T085729933889Z/calibrator_parameters.json`. It publishes to `calibration/window_aware/e12-frozen-v1`. Each recovered `tfidf_lr_<mode>.joblib` publishes to `pipelines/tfidf_lr_<mode>/e12-matched-v1`.

## Finalization evidence — 15 December 2026

The operator reported `staged_verified` on initial publication and `already_verified` on repeat execution for all six transformers and the calibrator. This records publication and idempotency evidence separately from the read-only integrity check. Runtime compatibility and platform development replay remain unverified. Platform approval and production inference remain disabled.

The pre-recovery `status` check revalidated all seven existing publications and reported `missing / unverified` for the three baselines at that point.

The operator reported that the earlier Kaggle R32 baseline backup fingerprints differ for all three candidates from the final baseline registry pinned at `823f161079579a67733cd90044b39ce948fc0169`. The cause of the discrepancy remains unresolved. The final fingerprints remain authoritative.

Git tree metadata confirmed the independent evaluation subtree in `eccd0c7b44472d25471c1356a285e8a6ab71d06a`. Its tree object `ee281d03ff7df491bd52bc6967cdced3d26a06de` also matches the subtree in the pre-finalization `dev` HEAD. The check used only tree paths and object IDs.

## R75 baseline recovery — 15 December 2026

The transferred R75 archive `codejit_e12_development_models_20261213T091803960930Z.zip` matched its historical size of 973,764 bytes and SHA-256 `39215d5cd0883a51565b2601fd7dbfcd00e965fa4fb2478eec20126377ecf24f` before ZIP inspection. All 18 central-directory entries passed path, duplicate and file-type checks. Each required pipeline appeared exactly once under `fitted_baselines/` and matched the pinned baseline registry before any extraction.

| Pipeline | Bytes | SHA-256 |
|---|---:|---|
| `tfidf_lr_message.joblib` | 240,662 | `add5dd167c952601c6aabc53f983b763471db174002741e8ee543d24934e1fbf` |
| `tfidf_lr_code.joblib` | 274,333 | `7340cb1535aed2f5a80ebec71b516007381dee5732d3c2314925a6590673e5ee` |
| `tfidf_lr_combined.joblib` | 275,634 | `02edfed2ec55b449ef7c41d23c1773e1f5dbe2fca200730024f77ca5e5b602c1` |

Only these three files were recovered into `codejit-e12/r75-authoritative-baseline-recovery`. The existing CLI returned `staged_verified` for each baseline, and repeat staging returned `already_verified` for all three. The read-only `status` run verified the receipts and bytes for all ten artifacts. This resolves the missing-baseline blocker using exact R75 bytes. No pipeline was deserialized and no independent evaluation contents were accessed. Runtime compatibility and development replay remain unverified. Platform approval and production inference remain disabled.

## Phase 4B.3.3 development verification policy

1. Use the verified staging receipts as the artifact inventory. Await semantic label review and explicit authorization of development-only fixtures and the isolated runtime.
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
