# Phase 4B.3.1 — Scientific artifact reconciliation and integration preparation

**Inspection date:** 14 December 2026, Asia/Colombo.  
**Repository snapshot:** `265d6ae` on `dev`.  
**Phase state:** reconciliation and design delivered; production inference remains disabled. **Phase 4B.3 is not complete.**

## 1. Executive summary

The scientific evidence is substantially newer than the platform's original artifact inventory. The preserved original-checkpoint registry identifies six CodeJIT transformer bundles, their native tokenizers and historical development predictions. Later records report historical transformer replay, matched conventional baselines, structural selection/coverage replay and a unified 17-candidate development replay. These are preserved scientific observations, not new results produced by this inspection.

Two explicitly identified archives exist in operator-controlled external storage. This phase verified their complete raw SHA256s and streamed the 36 registry-listed files from the original archive: all matched their expected fingerprints. Nothing was extracted or loaded. None of the six weights exists in its recorded repository model directory. The three fitted CodeJIT pipelines were not found beside their registry or under the local `models/` tree. Their authoritative metadata is available; executable pipeline bytes remain a recovery requirement.

Current checkout text files differ from several frozen byte fingerprints. The machine-readable inventory records the working-file digest, expected digest, HEAD Git-blob digest and a diagnostic CRLF-to-LF comparison separately. A line-ending explanation does **not** make the raw file acceptable to a strict loader. Do not edit frozen manifests, normalize research files in place, relax integrity checks or substitute a different checkpoint.

The final snapshot contains **82 entries: 45 raw mismatches, nine missing at recorded repository locations, two raw matches and 26 fingerprinted files without a recorded expected pin in the inspected indexes**. Of the 45 mismatches, 35 match both the expected HEAD Git-blob bytes and the diagnostic LF form; **ten remain unexplained by line endings**. These are all six candidate `results.json` files and the four message/combined `validation_predictions.csv` files. Their exact archived copies match the registry. Treat local and archived result/prediction snapshots as different artifacts until provenance is reconciled; no claim of semantic equivalence is made.

The platform has an authenticated tenant API, secure Next.js BFF, immutable model metadata, recovery tooling and a single GraphCodeBERT code-only offline diagnostic. It has no executing scan worker, production inference provider, baseline provider or full-patch/calibrated application adapter. Scientific historical transformers use FP16/batch four; structural inference uses FP32/batch four; the existing diagnostic uses FP32/batch one. These are distinct numerical contracts.

**Recommended next step after report review:** prepare a separate, bounded staging/provenance plan for original archive bytes, recover the three already-fitted baseline pipelines, and approve the development-only fixture/runtime policy. Then implement and verify a narrow unlabeled inference adapter. Do not call the evaluation runner from a public request handler.

## 2. Repository and branch state

The working tree was clean at inspection start. No branch was switched, fetched, merged or reset. Branch comparisons are against existing local remote-tracking references; their freshness was not established by a network fetch.

| Reference | Observed tip / relationship |
|---|---|
| `dev`, `origin/dev` | `265d6ae`; current branch, no recorded ahead/behind difference |
| `feature/research-platform`, `origin/feature/research-platform` | `f643f33`; current HEAD is one commit ahead |
| `dev-new`, `origin/dev-new` | `d4b4ca5` |
| `master`, `origin/master` | `a3d9ce0`; HEAD is zero commits ahead and one behind `origin/master` |
| Latest commit touching `platform/` and `platform/inference-runtime/` | `48ed4d89014ce2f64e21f1592240205cb2ec1219` — verified offline GraphCodeBERT runtime |

Scientific authority is artifact-specific rather than “whichever branch is newest”:

| Milestone | Commit | Evidence |
|---|---|---|
| Original six-checkpoint provenance | `2075d2b` | `reports/codejit_e12c_original_checkpoint_verification/20261213T084446409150Z/authoritative_checkpoint_registry.json` |
| Structural replay and matched baselines | `823f161` | `reports/codejit_e12c_structural_replay/20261213T091153991725Z/verification.json`; baseline registry below |
| Unified development replay | `4899ce4` | `reports/codejit_e12_unified_development_replay/20261213T092836339616Z/verification.json` |
| Final scientific protocol freeze | `910d6ff` | `reports/codejit_e12_frozen_protocol/protocol.json` |
| Independent-result preservation | `eccd0c7` | Git history only; independent predictions, metrics and analysis outputs were not opened |

The protocol metadata's historical authorization of an independent evaluation does not authorize this integration job to read that evaluation. No independent records, labels, patches, predictions or derived outcome metrics were used here. No scientific fitting, extraction, replay or threshold selection was executed.

## 3. Current platform architecture and inspected scope

```mermaid
flowchart LR
    Browser --> BFF[Next.js BFF]
    BFF --> Identity[Keycloak: OIDC / PKCE]
    BFF --> Redis[(Redis server sessions)]
    BFF --> API[FastAPI: JWT and tenant authorization]
    API --> DB[(PostgreSQL: memberships, RLS, composite FKs)]
    API --> Registry[Immutable model metadata]
    Operator --> Diagnostic[Isolated offline code-only diagnostic]
    Diagnostic --> Artifacts[Verified local safetensors / tokenizer]
    API -. proposed .-> Worker[Authorized worker with lease]
    Worker -. proposed .-> Adapter[Approved scientific inference adapter]
```

- `platform/backend/app/main.py`, `app/api/system.py`, `app/intelligence/registry.py`, `providers/base.py`, and `app/workers/contracts.py` establish the current boundaries. `UnavailableProvider` returns `inference_disabled`; capabilities report inference unavailable and scan execution planned.
- `platform/backend/app/models/domain.py` and `alembic/versions/0001_foundation.py` define seven tables: organizations, users, organization_memberships, repositories, scan_jobs, findings, audit_events. Findings storage does not imply a running findings service. No migration is changed or applied.
- `platform/docs/phase-5a-frontend.md`, `platform/frontend/package.json`, frontend route inventory and existing test definitions describe Next.js App Router/React, server-held tokens, same-origin BFF allowlisting and tenant-scoped caches. No frontend implementation is changed. Its `AGENTS.md` was read; no Next.js code writing was undertaken.
- `platform/infrastructure/docker/compose.yaml` declares PostgreSQL 16, Redis 7 and Keycloak 26.8.2 on loopback ports 55432, 56379 and 8180. Frontend/API documented ports are 3100/8002. Service health was not probed; configuration is not evidence that services are running now. Private `.env` files were not opened.
- `platform/docs/phase-4b1-checkpoint-recovery.md`, `phase-4b2-offline-inference.md`, `development-replay-protocol.md`, recovery CLI/source and `platform/inference-runtime/{offline,replay,tokenizer_parity,smoke}.py` supply the previous phase's design and recorded verification.
- Scientific sources inspected include common CodeJIT training/token construction, baseline input handling, E10 scope, E11 windowing/visibility/selection/reliability, and E12 checkpoint replay, structural inference, baselines, unified runner and execution contracts. They were read, not executed.

`README.md` and `platform/docs/model-artifact-inventory.md` remain useful historical platform snapshots, but the blanket missing-checkpoint/recovery-blocked narrative predates the six-original-checkpoint research reconciliation. They were not rewritten during this preparation phase. Platform registry readiness still correctly remains disabled.

## 4. Scientific artifact inventory

The companion [`phase-4b3-1-artifact-reconciliation.json`](phase-4b3-1-artifact-reconciliation.json) contains logical identifiers, actual repository paths, last tracked source revisions, expected/actual SHA256s, archive-member copies, availability, compatibility requirements and missing dependencies. A hash match establishes byte identity, not model approval or scientific validity.

### 4.1 Original transformer bundles

For each row, the model directory is `reports/codejit_<family>_v3/<mode>/<mode>/best_model/`. Historical predictions are in its parent directory as `validation_predictions.csv`. Those development CSVs were fingerprinted only; no prediction rows were parsed. Each authoritative bundle also binds `config.json`, `tokenizer.json`, `tokenizer_config.json` and parent `results.json`.

| Candidate | Family / mode | Original weight SHA256 |
|---|---|---|
| `codebert_code` | codebert / code | `5eab7ea54c7568e87e50682cc642b066b9116b594c1f678c1a91abbd7e22ad1d` |
| `codebert_combined` | codebert / combined | `259646cd800367283dc3baef3b67b570653a27334d73f76d153e2954f64a9287` |
| `codebert_message` | codebert / message | `1e9f9718e0f5aca5c68f223a0e7cc0a42a3c2e4f7a61d6c5773d4a0a5bc4b82c` |
| `graphcodebert_code` | graphcodebert / code | `e045bb03c82c60ebf85e9c29864e10c189d44ae26c0a9bcf05eeb7667b0dc6f7` |
| `graphcodebert_combined` | graphcodebert / combined | `4bb45ad25818900fcbdc54ffad2f53db67e008e1ca6f1e9d1276ca93b814aff7` |
| `graphcodebert_message` | graphcodebert / message | `f11d3796530f94931d1b099ca7499009e78ffe87abcce4802fe949d1afbebcfe` |

Each archived weight has 498,612,824 bytes. All six are available **inside the verified original archive**, not as staged repository weights. The CodeBERT native tokenizer digest is `ca59632112d18bffd237dbfa1f5b5c35d92b30d0587165e473cea7f763d4ad62`; GraphCodeBERT's is `2bb1a22cfbe25b8e5a232b7fc4d7fc5073923b45724a5f813b00811bb6620f66`. Exact configuration and tokenizer-config fingerprints are enumerated per file in the JSON.

| External artifact | Portable archive identity | Verified SHA256 |
|---|---|---|
| Original six-model backup, 3,013,591,914 bytes | `codejit_e07_checkpoints_backup.zip` | `5af5887bc6d709e28e6e91a7e8c178a1d2f19e93b9442958341289c9760ffed5` |
| Four-model recovery package, 2,008,864,303 bytes | `codejit_original_checkpoint_recovery.zip` | `8d975a8cfb434cb6dd7562df2a0822ae994b20bd65c132a05068eab2c0c6f11e` |

All 36 original-archive bundle members match. The four-model package's complete archive hash matches; its members were not redundantly rehashed. No archive was extracted. External archives and ignored weights are not included in a normal Git checkout.

`original_checkpoint_provenance.json` records that only two then-current Kaggle weights matched the original archive and only three matched the previous expected set. Therefore older recovery expectations are not a substitute for this authoritative registry. Preserve those discrepancies; do not overwrite an existing “best_model” directory with an arbitrarily chosen recovery.

### 4.2 Fitted conventional pipelines and calibration

Baseline registry: `reports/codejit_e12c_matched_baselines/20261213T091123337599Z/baseline_registry.json`, commit `823f161`. It records fitted scikit-learn 1.6.1 Pipelines containing both TF-IDF and logistic regression, with successful preserved reload-prediction parity. Separate vectorizer files must not be invented for these pipelines.

| Pipeline filename / candidate | Expected SHA256 | Local finding |
|---|---|---|
| `tfidf_lr_message.joblib` | `add5dd167c952601c6aabc53f983b763471db174002741e8ee543d24934e1fbf` | Missing beside registry and in inspected `models/` tree |
| `tfidf_lr_code.joblib` | `7340cb1535aed2f5a80ebec71b516007381dee5732d3c2314925a6590673e5ee` | Same |
| `tfidf_lr_combined.joblib` | `02edfed2ec55b449ef7c41d23c1773e1f5dbe2fca200730024f77ca5e5b602c1` | Same |

The registry supplies filenames, not an authoritative external installation path. The adjacent path in the JSON is an explicitly identified check location, **not** an assertion that this is where the models originally lived. Other private disks/accounts were not searched. Existing Big-Vul pickle groups in `model-artifact-inventory.md` are separate, unverified function-level artifacts and cannot replace these CodeJIT pipelines. No pickle/joblib was deserialized.

Frozen calibrator: `reports/codejit_e12c_final_calibrator/20261213T085729933889Z/calibrator_parameters.json`; expected raw SHA256 `c6486aa0b36b6b5f4eced1e11117e21f5613ea8fbfffbff797dd6c788643e28f`. The JSON parameters are present, but local raw bytes differ. Obtain the exact pinned version through a separately verified bundle/Git blob rather than rewriting this frozen file.

Its recorded fit scope is 323 development-validation commits / 63 repositories. Features are clipped-score logit and `log1p(actual_windows)`, in that order; **both are standardized using the saved mean and scale** before the saved logistic coefficients/intercept and sigmoid are applied. Preserve classes `[0,1]` and threshold 0.5. The full-development fitted calibrator's development predictions are in-sample, as explicitly recorded by the unified verification; they are parity fixtures, not an independent estimate of calibration benefit. No calibration was fitted here.

### 4.3 Source and frozen metadata bindings

| Capability | Actual implementation |
|---|---|
| Historical message/code/combined encoding | `src/train_codejit_codebert.py:build_tokens`; `src/codejit_e12_transformer_replay.py:replay_checkpoint` |
| Original prefix extraction | `src/run_codejit_large_baselines.py:load_records` |
| Fitted baseline representation/inference | `src/codejit_e12_baselines.py:build_texts,predict_baseline` |
| Full-patch preparation, union coverage and max aggregation | `src/codejit_e12_structural_inference.py:prepare_patch,aggregate_patch` |
| Candidate windows, contiguous/uniform selection | `src/analyze_codejit_e11c2_uniform_selection.py` |
| Changed-line parsing / native offset mapping | `src/analyze_codejit_e11c1_changed_line_coverage.py` |
| Greedy selection | `src/codejit_greedy_window_selection.py` |
| Seeded random selection | `src/codejit_random_window_selection.py` |
| Shared structural method assembly | `src/codejit_e12_window_runner.py` |
| FP32 window inference | `src/analyze_codejit_e11b2_fullpatch.py:infer_sequences` |
| Calibration features and frozen-parameter application | `src/analyze_codejit_e11d3_reliability.py:features`; `src/codejit_e12_structural_inference.py:calibrate_greedy` |
| Scientific orchestration, not a public provider | `src/codejit_e12_unified_runner.py` |
| Final protocol and expected artifact identities | `reports/codejit_e12_frozen_protocol/{protocol,model_inventory}.json` |
| Runtime/dependency inventory and pre-execution development policy | `reports/codejit_e12_final_preparation/20261213T092746318016Z/` metadata named in companion JSON |

The train/validation manifests are fingerprinted without parsing rows. Frozen expected SHA256s are `22fe1a4a193865c47ab1276752d82f4c4b7ca65c9128882a363df938be124981` and `1e284c9c6647b615fce51a9bb33a9da7112edf0fca33bdbb72d866e818ab15c1`; local raw fingerprints differ. Their original bytes exist in preserved evidence/archived material but must be staged with provenance, never repaired in place. The independent/cohort manifest itself was not opened.

## 5. Runtime compatibility matrix

| Property | Authoritative scientific behavior | Existing platform behavior / conclusion |
|---|---|---|
| Architecture | Binary RoBERTa sequence classification, CodeBERT/GraphCodeBERT initializations | Explicit RoBERTa code-only loader, 124,647,170 parameters, two outputs; no six-model dispatcher |
| Graph structure | Sequence inputs, no explicit downstream data-flow extraction | Preserve this description; “GraphCodeBERT” does not imply implemented graph analysis |
| Loading | Original safetensors; local-only native tokenizer/model; preserved bundle pins | One model/version, four-file layout, strict hash/loading-key checks. New artifacts require reviewed policies; never weaken existing checks |
| Tokenizer | `AutoTokenizer` from original native bundle; BOS/EOS/PAD 0/2/1 | `RobertaTokenizerFast`, right-padding checks. Synthetic same-runtime native parity is recorded; cross-runtime and all-mode parity remain to verify |
| Message-only | `<s> message[:254] </s>` | Unsupported by diagnostic |
| Code prefix | First 32,768 **bytes**, UTF-8 replacement decode, first 254 content IDs, BOS/EOS | Implemented for code only; maximum input 256, advertised tokenizer length 512 is not the research budget |
| Combined | `<s> message </s></s> code </s>`; capacity 252, nominal message budget 64, unused code capacity reassigned to message | Unsupported. Must reuse exact allocation, not generic tokenizer pair truncation |
| Padding / masks | Dynamic longest-in-batch padding; replay explicitly constructs masks | Dynamic padding exists for a single sequence; multi-record padding has not been replayed by the platform |
| Historical transformer numerics | FP16 CUDA autocast, batch 4; float32 softmax column 1 | FP32, batch 1 CPU/CUDA diagnostic. Confirmed execution-contract mismatch, not an assertion that every decision differs |
| Structural numerics | FP32, batch 4, highest float32 matmul precision | No structural adapter. Research `infer_sequences` calls CUDA synchronize unconditionally, so it cannot be directly reused on CPU |
| Full patch | Full UTF-8 patch tokenization with offsets | Diagnostic always uses byte prefix; cannot claim full-patch support |
| Windows | 254 content IDs, overlap 32, stride 222; tail retained; budget min(8, candidates) | Not implemented in application |
| Selection | Contiguous, uniform, anchored greedy, anchored deterministic random | No application equivalent; exact indices/order needed before score comparisons |
| Greedy objective | First candidate anchored; lexicographic new lines, hunks, files, new content tokens, then lowest index | Reuse existing pure implementation; not a weighted sum or global optimum |
| Random policy | SHA256 ordering over `E11-C4|seed|repo|commit_id|index`, first candidate anchored; seeds 42/123/2026 | Do not replace with NumPy/Python RNG or discard repository/commit identity |
| Aggregation | Max over selected window scores; actual selected count retained | Unsupported. Preserve batching and sequence deduplication/order when testing parity |
| Visibility | Offset-based changed-line/hunk/file exposure, union-based complete-line coverage | Byte/token counts only. Unknown changed-line visibility must remain null |
| Calibration | Ordered logit/log1p features, saved standardization, coefficients, intercept, sigmoid | No fitted calibration path; registry permits only unknown/uncalibrated today |
| Threshold | Frozen comparison 0.5; historical tuned thresholds are separate metadata | Diagnostic records 0.5/0.24 and deployment null. No operational threshold has been approved |
| Positive-class semantics | `softmax(logits.float())[:,1]`; historically inferred CodeJIT label | Label attestation is still `pending`; do not rename scores “confirmed vulnerability probability” |
| Inputs / orchestration | Evaluation DataFrames require labels and sort identities; load multiple model candidates | Public inputs must be unlabeled. Reuse inference functions behind an adapter; do not fabricate labels or expose `run_candidates` |
| Reliability acceptance | Historical and structural development probability tolerance 0.0001 in specified runtimes | Diagnostic FP32/batch-one needs its own accepted replay evidence; synthetic success is insufficient |

`platform/inference-runtime/requirements.cpu.proposed.txt` is explicitly a proposal, not a certified lock. Scientific recorded runtime: Python 3.13.15, torch 2.11.0+cu128, Transformers 5.16.1, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1, CUDA 12.8 / Tesla T4. Previous diagnostic documentation records a different Python/PyTorch/Transformers/tokenizers environment and GTX 1650 Max-Q. This inspection's system Python has no installed ML stack; no inference dependencies were installed or image rebuilt. Package presence in another environment was not inferred from this interpreter's absence.

## 6. Confirmed blockers and missing evidence

1. **Staging mismatch:** authoritative bytes are available in archives but no six-model runtime bundle is staged. Recovery CLI currently accepts only selected GraphCodeBERT code-only prefixes. Its 1 GiB archive cap and 32-entry limit do not accept the 3.01 GB/44-entry original archive; the 2.01 GB recovery archive also exceeds the archive cap. Do not raise limits globally to make it pass. A reviewed per-candidate bounded staging procedure is needed.
2. **Raw-byte mismatches:** working-tree metadata/manifests/sources must not be fed to pinned scientific replay until exact trusted bytes are staged separately. The JSON reports the diagnostic explanation without making a loader exception.
   - The six local `reports/codejit_{codebert,graphcodebert}_v3/{message,code,combined}/{same_mode}/results.json` files do not reproduce the archive/registry pin even after a diagnostic CRLF-to-LF comparison.
   - The four local message/combined `validation_predictions.csv` files for both transformer families also remain different after that comparison. The two code-only validation files' differences are explained by line endings.
   - This phase did not parse these CSVs or compare their scientific outcomes. Archive-member byte matches identify the available trusted replay references; they do not explain why the local versions differ.
3. **Missing fitted baseline bytes:** preserved registry/reload evidence exists, but local fitted CodeJIT pipelines remain unavailable at inspected locations. Do not retrain as a recovery shortcut.
4. **Platform evidence is not scientific approval:** pending semantic label attestation, the platform's development fixture-provenance package, reviewed numerical policy and dependency/image lock remain unresolved. Historical original training environment reconstruction is explicitly incomplete in the scientific registry.
5. **No native replay this phase:** preserved scientific records report 1,938 historical transformer predictions with zero disagreements and a unified 5,491-prediction / 17-candidate development replay on 323 commits / 63 repositories. These were read as summary metadata; they were not reproduced in this machine/environment.
6. **Calibration promotion needs schema work:** platform registry/output semantics do not yet encode a reviewed fitted calibration artifact and full-patch selection configuration. Existing immutable records cannot be edited in place to mark readiness.
7. **Worker/security integration absent:** lease authorization, idempotent execution persistence, queue dispatch, cancellation during execution and findings response paths are contracts, not running infrastructure.
8. **CPU scientific equivalence unresolved:** CPU loadability was previously demonstrated for a diagnostic. It is not historical FP16 parity, and structural CUDA synchronization requires a device-aware wrapper. No CPU fallback may silently claim CUDA parity.

## 7. Proposed integration architecture

Keep FastAPI, authentication, memberships, RLS and the existing BFF unchanged. The future runtime boundary should consume an unlabeled, validated `CommitInput` plus a trusted operator-resolved immutable execution specification. It must never accept artifact paths, hash overrides, pickle bytes or review attestations from an API caller.

An execution specification should bind model/version and evidence type; all model/config/tokenizer digests; source implementation pins; input mode and byte-decoding/token policies; model length and combined allocation; device, dtype, batch schedule and runtime image; selection method/budget/seed; aggregation; frozen calibration digest/feature order/scaler; threshold/provenance; and approval state. Do not fuse Big-Vul function probabilities with CodeJIT commit scores. Function providers stay separate and require their own source-state and model verification.

Proposed adapter responsibilities:

1. **Baseline adapter:** load only an allowlisted, independently hash-verified fitted Pipeline in the isolated runtime; require known classes and estimator/vectorizer configuration. Preserve exact `MESSAGE {message}\nCODE {patch}` combined text and upstream byte-prefix policy. Pickle/joblib execution is trusted-operator-only.
2. **Historical transformer adapter:** reuse `build_tokens`; preserve native IDs, pair separators, padding and reviewed FP16/batch-four behavior. A CPU/FP32 profile is a separate verified configuration, not an automatic substitute.
3. **Structural adapter:** reuse candidate generation, offsets/parser, membership masks, selection and coverage/aggregation functions. Preserve greedy/random anchor and tie-breaks. Implement device-aware execution around the shared numerical path without editing frozen scientific files. Bound transport bytes, full tokenization and candidate construction independently of the eight-inference-window budget.
4. **Frozen calibration adapter:** validate parameter shapes/finiteness/scales/classes, bind exact development-fit artifact to Greedy-8/max/actual-count semantics, and apply saved standardization and sigmoid. No `.fit`, no coefficient inference, no threshold search.
5. **Output assembler:** map results to existing typed evidence contracts; retain raw versus calibrated score provenance, measured visibility and explanation limitations. Unsupported/incompatible/unavailable outputs carry no invented score, decision, duration, coverage or attribution. Full-patch and prefix coverage must be distinguished explicitly.

Research `assert` statements and evaluator-required labels are not a production validation layer. Wrap imported pure functions in explicit runtime checks and a labeled-free adapter, with no training/evaluation entry points reachable from workers. Scope imports and dependency versions deliberately; research modules import analysis libraries and repository path constants. Do not mount all research reports or any independent allocation into runtime containers.

Future scan execution should follow `platform/docs/inference-contract.md`: short tenant-authorized claim transaction; bounded inference outside the database transaction; fresh transaction validates lease/cancellation and atomically persists findings and completion. Use restricted worker credentials, immutable pins, at-least-once delivery with idempotency, bounded retries and safe error codes. Request-supplied tenant IDs are not worker authorization. The existing contracts do not yet enforce those operational controls.

## 8. Staged verification plan

All fixtures must be synthetic or explicitly identified development-validation artifacts. Do not open the independent cohort to resolve an implementation discrepancy.

| Gate | Verification evidence and acceptance | Present state |
|---|---|---|
| A: byte identity | Exact complete archive, model, tokenizer, config, source and calibrator SHA256 matches; fail on missing/mismatch/duplicate paths | Original archive and 36 members verified here; local raw mismatches retained; no promotion |
| B: runtime | Reviewed image and complete dependency inventory/lock; offline native loads; no loading-key discrepancies or remote code | Previous one-model diagnostic documented; six-mode runtime still requires approval |
| C: native tokenization | Exact bytes/decoded text/token IDs/BOS/EOS/separators/masks and dynamic padding for all modes; byte boundary, malformed UTF-8, empty/short/long and variable-length fixtures | Prior code-only same-runtime parity documented; all-mode/cross-runtime replay pending |
| D: representations | Development manifest identity, original patch provenance, byte cap and exact combined baseline string; unlabeled production request equivalence | Metadata/fingerprints inspected; no fixture bundle assembled |
| E: historical transformers | Frozen 323-commit/63-repository validation order and batch four; per-configuration FP16, positive column 1; max absolute probability difference ≤0.0001 under preserved contract; report decisions separately | Six-model summary records zero disagreements and max difference about 1.11e-16; not locally rerun |
| F: conventional baselines | Trusted pipelines/classes/feature representation; compare historical development scores, not only rounded metrics | Preserved reload parity reported; numeric tolerance not established here and requires review before a new replay |
| G: candidate/selection parity | Exact candidate start/end tuples and ordered selected IDs, actual counts; contiguous/uniform/greedy/random; small/exhausted candidate cases; anchored tie-breaks | Preserved structural summary reports selection parity; local adapter verification pending |
| H: structural visibility | Exact counts/eligibility/union memberships; distinguish partial versus complete lines, mean versus pooled measures; no vulnerable-line claim | Preserved coverage parity reported; application has no equivalent implementation |
| I: window scores | FP32/batch four with recorded matmul/device/runtime, same deduplicated sequence order; probability tolerance 0.0001 from preserved structural replay | Existing per-window reimplementation/CPU path needs review; no new per-window tolerance inferred from a commit-level result |
| J: aggregation | Same selected-score membership and max operation; compare commit scores within established structural tolerance and decisions at 0.5 | Proposed adapter; inspect exact intermediate scores, not only final metrics |
| K: calibration | Exact parameters, clipped logit epsilon from preserved feature source, `log1p(actual count)`, saved scaler and class order; compare development scores | Frozen artifact exists; a dedicated calibration numeric tolerance must be reviewed, not invented from plotted rounding |
| L: decisions | Report classification disagreements and score discrepancies separately at each named historical threshold; zero disagreements is necessary for exact historical decision replay but not sufficient for probability parity | Preserved summaries report zero; deployment threshold remains unapproved |
| M: response / failure | Typed commit/function targets, calibration/coverage consistency; missing/changed files, unsupported mode, non-finite output, wrong dimensions, OOM/timeout and invalid count all fail closed | Existing contract/recovery unit tests run; no executing provider/API added |
| N: isolation | PostgreSQL RLS, membership RBAC, composite tenant FKs, lease/job authorization, duplicate delivery/cancellation/stale completion and redaction | Unit regressions pass; 12 service-dependent tests not executed; future-worker cases need implementation |

For exact integer/identity/token/selection contracts, require equality. Preserved structural tolerance is 0.0001 under its recorded configuration; do not export it automatically to CPU, a changed batching schedule, calibration arithmetic or all intermediate window scores. Where preserved evidence only establishes aggregate parity, review the granular criterion before running the new replay. Do not use independent outcomes to choose an acceptance tolerance.

The earlier E11-A FP32 replay recorded full classification agreement but maximum difference 0.0006083846092224121, exceeding its 0.0001 criterion; the subsequent FP16 recovery evidence is a different configuration. Preserve both observations rather than silently increasing the tolerance.

## 9. Recommended implementation sequence

1. Review this report, discrepancy inventory, candidate scope and proposed numerical profiles. No candidate ranking is taken from independent outcomes.
2. Recover the three fitted baseline Pipelines from their original research storage. Record exact external paths and verify the registry fingerprints without deserializing in the web process.
3. Prepare bounded original per-candidate staging bundles outside frozen research paths. Verify exact raw metadata, manifests, historical development predictions and calibrator bytes. Record approval and extraction provenance; preserve existing checkout and archive bytes.
4. Resolve semantic attestation and lock the isolated inference environment. Establish distinct historical transformer, structural and optional CPU profiles. Do not edit the existing immutable registry version.
5. Implement the narrow unlabeled adapter and provenance specification, reusing scientific pure functions. Perform gates A–L on approved development fixtures. Return safe unavailable states until all required gates pass.
6. Add tenant-authorized worker persistence/lease/idempotency/cancellation with reviewed migrations if necessary; run service-dependent isolation tests and gates M–N. Do not reuse a migration owner or broaden RLS bypass privileges.
7. Introduce an explicitly reviewed new registry version/readiness state and a bounded advisory-only execution path. Add CI advisory artifacts later. No frontend redesign, agentic feature or Kubernetes deployment is part of this phase.

## 10. Definition of done for Phase 4B.3

Phase 4B.3 requires all of the following, not merely this report:

- Authentic model/pipeline/tokenizer/config/calibration bytes are staged and pinned, with original discrepancies resolved explicitly rather than hidden.
- Development-only provenance, labels, preprocessing, batching/device/dtype, native loading and replay are approved and reproducible. All numerical acceptance criteria are declared before replay; unresolved tolerance gaps are closed by review.
- Conventional, historical transformer and structural/calibrated adapters operate on unlabeled inputs, with compatible provenance and fail-closed outputs; CPU/GPU support is reported only for verified profiles.
- Application contract/registry changes are versioned and reviewed; Big-Vul/CodeJIT targets remain separate; no cross-dataset probability fusion is introduced.
- Authorized workers enforce tenancy, leases, idempotency, resource limits, cancellation, retries and atomic evidence persistence. Integration/security regression tests pass against the provisioned synthetic services.
- Operational error/availability/calibration/coverage semantics and safe audit records are verified end to end. A pending scan request is not displayed as a completed analysis.
- Independent protocols/manifests/predictions/metrics/reports remain unchanged and unused for implementation decisions. No training or calibration fitting is used as artifact recovery.

## 11. Verification performed and exact deliverables

New files only:

1. `platform/docs/phase-4b3-1-scientific-reconciliation.md` — this report.
2. `platform/docs/phase-4b3-1-artifact-reconciliation.json` — reproducible inspection snapshot.
3. `platform/backend/scripts/reconcile_scientific_artifacts.py` — standard-library-only allowlisted inspection/hash utility. Refuses output overwrite, does not extract, import research code, deserialize models or follow inventory targets into independent artifacts.
4. `platform/backend/tests/test_scientific_reconciliation.py` — 16 synthetic safety tests: the original six plus targeted registry path, fingerprint conflict, ZIP file-type, redirect, import and privacy regression cases.

Original archive reconciliation command, from repository root. Supply the two operator-controlled absolute archive paths through the variables below; personal parent directories are intentionally omitted from version-controlled output:

```powershell
python -B platform/backend/scripts/reconcile_scientific_artifacts.py `
  --original-archive $OriginalCheckpointArchive `
  --recovery-archive $RecoveryCheckpointArchive `
  --output platform/docs/phase-4b3-1-artifact-reconciliation.json
```

It creates a new output only; future runs must choose a new snapshot filename. Expected hashes come from preserved scientific metadata, not from a new signature/trust service. This operator tool assumes trusted, quiescent checkout/archive files; it is not a hardened concurrent production loader. Working files and archive members are compared without extraction or in-place normalization.

Observed command result: 82 entries, the status counts reported above, two complete matching archive hashes and 36 matching original bundle-member hashes. The snapshot was regenerated after adding Git-blob/line-ending diagnostic fields and fixed metadata-index allowlisting; this changed only the newly generated platform inspection output.

Backend regression command, run from `platform/backend`. Supply synthetic database/Redis URLs pointing at unreachable loopback port 1 through the named variables; no real credentials or private configuration are used:

```powershell
$env:VULNINTEL_DATABASE_URL=$SyntheticDatabaseUrl
$env:VULNINTEL_REDIS_URL=$SyntheticRedisUrl
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TEMP = python -c "import tempfile; from pathlib import Path; print(Path(tempfile.gettempdir()).resolve())"
$env:TMP=$env:TEMP
.\.venv\Scripts\python.exe -B -m pytest tests -q -p no:cacheprovider `
  -m 'not integration and not identity'
```

**Initial Phase 4B.3.1 result, before targeted review:** 102 passed, 12 deselected, 27 subtests passed, one existing Starlette/httpx deprecation warning. The first run, using the inherited 8.3 temporary-directory alias, had 94 passed / two failures / 12 deselected; both failures were existing strict path checks seeing `redirected_path` before the expected later validation. Re-running with the canonical long temporary path passed, without weakening the path checks or modifying existing tests. Synthetic safety tests establish no scientific inference parity.

The original six focused cases also passed separately. The expanded final targeted-review results supersede those initial counts below.

No live database/identity service tests, frontend rebuild, model inference, retraining, fresh evaluation, archive extraction or deployment was performed. Git branch/reference checks, raw artifact hashes and `git diff --check` are read-only verification. No existing runtime, frozen research, registry, README, frontend or migration file was edited. The four deliverables are new untracked files ready for review; no automatic `git add`, commit or push was performed.

## 12. Final targeted safety review — 14 December 2026

The review made these changes within the same four deliverables:

- Confirmed the explicit `import re` and added a smoke regression for the compiled bundle pattern.
- Added a complete registry-derived-path preflight before target artifact filesystem access. The original archive member must be the exact safetensors member for its validated candidate; every bundle file must belong to that candidate; baseline filenames must match their validated identifiers. The availability check now uses `local_path`, including its redirect/containment checks, instead of joining an unchecked registry string.
- Added conflict-detecting SHA256 merging across all three metadata inventories and registry bundles/baseline records. Identical repeated pins are accepted; contradictory pins, malformed fingerprints and unsafe relative paths abort. A conflicting batch cannot partially update the accepted pin map. Actual metadata preflight found zero conflicts.
- Reject Unix symlinks, FIFOs, sockets, device entries, invalid directory/file representations and Windows device/reparse attributes before opening ZIP member contents. Check all central-directory entries, including unselected members. Ordinary ZIP directories may exist but cannot be opened as model files; Windows mode-less and Unix regular files remain supported.
- Removed host-specific archive parent directories from the report and inventory, retaining archive filenames, complete digests and operator-supplied-external-location descriptors. Future tool output also omits those host paths. Replaced personal path examples and credential-shaped synthetic connection literals in the report with operator/test variables. No private configuration was read.
- Added ten focused synthetic regression tests. The report/inventory privacy scan checked personal absolute paths, credential-bearing URIs, private-key headers, JWT literals and common service-token forms; no matches remained. Manual field review retained only artifact/evidence/runtime metadata needed for traceability.

**Archive verification was not repeated.** Only central-directory metadata was checked against the new member-type policy: 44 original-archive entries and 26 recovery-archive entries passed. No archive member contents were opened, no complete hashes were recalculated, no files were extracted and no models were deserialized. The inventory preserves the original 82 entries, status counts, archive hashes and 36 member hashes; its added review metadata identifies this later metadata-only check rather than presenting it as a fresh content verification.

Actual final commands and results:

| Command | Result |
|---|---|
| `python -B platform/backend/tests/test_scientific_reconciliation.py -v` from repository root | **16 passed**, 0.328 seconds |
| `.venv/Scripts/python.exe -B -m pytest tests -q -p no:cacheprovider -m 'not integration and not identity'` from `platform/backend`, with synthetic loopback configuration and canonical temporary path | **112 passed, 12 deselected, 45 subtests passed**, 13.01 seconds; one existing Starlette/httpx deprecation warning |
| Registry/metadata preflight | All derived paths accepted; zero contradictory fingerprints |
| Inventory/report privacy scan and exact pending-file set assertion | Passed; only the four intended files |
| `git diff --check` | Exit 0; tracked-file diffs remain empty |

The 12 service-dependent cases remain unexecuted. No frozen scientific artifacts or independent evaluation records were accessed for this targeted review. Production inference and approval states remain unchanged. No commit or push was performed.
