# E11-C4: Controlled Window Selection and Classification Evaluation

## Objective

Evaluate whether deterministic greedy changed-code-aware
window selection improves structural visibility and commit-level
classification relative to contiguous, uniform and seeded random
window selection under matched maximum window budgets.

## Experimental design

- Frozen GraphCodeBERT code-only checkpoint.
- Development validation cohort: 323 commits from 63 repositories.
- Positive labels: 164.
- Negative labels: 159.
- Window budgets: 1, 2, 4, 8, 16, 32 and 64.
- Selection methods: contiguous, uniform, greedy and random
  controls using seeds 42, 123 and 2026.
- Aggregation: maximum, mean and top-3 mean.
- Classification threshold: 0.5.
- Primary comparison: eight windows with maximum aggregation.
- Primary comparison specified after structural analysis but
  before E11-C4 classification inference.
- No model retraining.
- Independent held-out test cohort remains sealed.

## Reproducibility verification

- Frozen protocol and artifact fingerprints verified.
- 107,532 logical window selections.
- 11,696 unique candidate locations.
- 11,690 unique commit-specific model inputs.
- 6,433 historical unique model inputs.
- 5,257 newly evaluated unique model inputs.
- Historical window replay: 6,439 rows.
- Maximum window score difference: 2.3841857915707365e-07.
- Historical commit replay: 6,783 rows.
- Maximum commit score difference: 3.9736429924275285e-08.
- Original numerical tolerance: 0.0001.
- Zero historical classification disagreements.
- Budget-one and exhausted-candidate equivalence passed.
- 40,698 commit-level predictions.
- 378 classification metric configurations.
- 105 paired error comparisons.

## Primary structural findings

At eight windows:

- Contiguous pooled changed-line coverage: 8.3790%.
- Uniform pooled changed-line coverage: 9.2780%.
- Random-control mean coverage: 9.3884%.
- Greedy pooled changed-line coverage: 14.5890%.
- Greedy absolute improvement over contiguous: 6.2100
  percentage points.
- Relative improvement over contiguous: approximately 74.11%.
- Mean per-commit changed-line coverage improvement over
  contiguous: 9.47703 percentage points.

Greedy selection achieved the highest pooled changed-line
coverage at every evaluated budget above one.

## Primary classification findings

At eight windows with maximum aggregation:

| Metric | Contiguous | Greedy |
|---|---:|---:|
| Accuracy | 0.68731 | 0.70898 |
| Precision | 0.66154 | 0.67677 |
| Recall | 0.78659 | 0.81707 |
| F1 | 0.71866 | 0.74033 |
| MCC | 0.37971 | 0.42552 |
| ROC-AUC | 0.74824 | 0.76312 |
| Average precision | 0.75056 | 0.76930 |

Exact primary F1 difference: 0.021668539066467596.

Greedy selection outperformed contiguous, uniform and all
three random controls in observed primary F1.

## Paired classification transitions

Greedy versus contiguous at eight windows:

- False negatives recovered: 5.
- True positives lost: 0.
- False positives introduced: 1.
- False positives corrected: 3.
- Total classification changes: 9.
- Net additional correct classifications: 7.

## Budget sensitivity

Maximum-aggregation greedy F1 exceeded contiguous F1 at
budgets 2, 4, 8 and 16.

At budgets 32 and 64, all selection methods achieved the same
observed maximum-aggregation F1.

Greedy selection at eight windows achieved higher observed F1
than contiguous selection at budgets 16, 32 and 64.

This suggests potential budget-efficient classification but
does not establish production latency or throughput gains.

## Aggregation sensitivity

Maximum aggregation achieved the highest observed greedy F1.

Mean aggregation generally deteriorated with increasing budgets.

Greedy selection underperformed contiguous selection at budget
four with mean aggregation.

Uniform selection slightly outperformed greedy selection at
budget eight with top-3 mean aggregation.

Structural coverage gains do not guarantee classification gains.

## Byte-truncated subgroup

The historically byte-truncated subgroup contains 44 commits,
including 41 positive and three negative labels.

Greedy achieved observed F1 of 0.97619 at budgets four and eight.

However, an always-positive classifier achieves approximately
0.96471 F1 on this highly imbalanced subgroup.

Consequently, subgroup F1 must be interpreted alongside
class imbalance, specificity and classification error counts.

## Computational observations

- GPU: Tesla T4.
- Precision: FP32.
- Batch size: 4.
- PyTorch: 2.11.0+cu128.
- Transformers: 5.16.1.
- CUDA: 12.8.
- Peak allocated CUDA memory: 519.75048828125 MiB.
- Internal experiment runtime: 270.04369740699985 seconds.
- Deduplication reduction: approximately 89.13%.

Deduplicated inference runtime is not individual-method
end-to-end latency.

## Limitations

1. Exploratory development-validation evaluation.
2. Primary comparison specified after structural analysis.
3. Statistical significance has not yet been established.
4. Independent generalization has not yet been evaluated.
5. Random seeds are not independent validation datasets.
6. Window scores are not calibrated vulnerability probabilities.
7. Matched window counts do not guarantee identical token counts.
8. Structural visibility does not establish vulnerability
   localization or semantic understanding.
9. Dataset labels are not independently verified vulnerability
   ground truth for every commit.
10. Patch-size and window-count confounding require further study.
11. The checkpoint was trained on commit-prefix inputs rather
    than explicitly supervised arbitrary vulnerability windows.
12. Production inference efficiency remains unverified.

## Next experiment

E11-D will quantify uncertainty through paired repository-
clustered bootstrap analysis.

Subsequent development experiments will investigate patch-size
and window-count bias, calibration and reliability-aware
decision policies.

The independent held-out test remains sealed until the complete
evaluation protocol and final configuration are frozen.
