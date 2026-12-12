# E11-B2 — Full-Patch Multi-Window Inference

## Objective

Investigate the independent effects of removing the historical
32 KiB patch byte cap and increasing the contiguous inference
window budget.

## Experimental allocation

- Development validation: 323 commits across 63 repositories.
- Positive labels: 164.
- Negative labels: 159.
- Independent held-out test allocation remains sealed.
- Frozen GraphCodeBERT code-only checkpoint.
- No retraining or checkpoint modification.

## Experimental configuration

- Maximum model sequence length: 256.
- Content tokens per window: 254.
- Overlap: 32 tokens.
- Stride: 222 tokens.
- Budgets: 1, 2, 4, 8, 16, 32, 64.
- Aggregation: max, mean, top-3 mean.
- Input modes: capped and full patch.
- Classification threshold: 0.50.
- FP32 inference, batch size 4.
- Tesla T4 GPU.

## Reproducibility

All 15 historical E11-B1 configurations passed numerical
parity within the predeclared tolerance of 0.0001.

No classification disagreements were observed.

The original E11-A historical numerical discrepancy remains
documented and is not retrospectively reclassified as passed.

## Finding 1 — Input reachability

Removing the byte cap increased the available token volume
from 1,466,143 to 5,675,617 tokens.

Window inputs remained identical for every validation commit
at budgets up to and including 32.

At budget 64, removing the byte cap changed window inputs
for 13 commits, all carrying positive dataset labels.

## Finding 2 — Classification improvement

Max aggregation improved validation F1 from 0.636986
at one window to 0.733696 at 32 and 64 windows.

This represents approximately 9.67 percentage points of
absolute F1 improvement without retraining.

Recall increased from 0.567073 to 0.823171.

Precision decreased from 0.726562 to 0.661765.

False negatives decreased from 71 to 29, while false
positives increased from 35 to 69.

## Finding 3 — Diminishing returns

At 16 windows, max aggregation achieved F1 of 0.732240.

Increasing the budget to 32 produced only a small additional
F1 improvement. Increasing it to 64 produced no further
F1 improvement at the fixed classification threshold.

The 16-window configuration required 2,984 logical capped
windows compared with 6,377 at budget 64.

This makes budget 16 an efficiency-oriented candidate,
not a finalized deployment configuration.

## Finding 4 — Isolated byte-cap effect

Removing the byte cap produced no classification changes
across any evaluated budget or aggregation method.

At budget 64, mean aggregation changed scores for 13 commits
and top-3 mean changed the score for one commit.

Max aggregation scores remained identical.

This does not establish that information beyond the byte cap
is irrelevant. It establishes that cap removal alone did not
improve classification under the tested mechanism.

## Finding 5 — Aggregation behaviour

Max aggregation produced the highest observed validation F1.

Mean aggregation declined to F1 of 0.498024 at budget 64.

Top-3 mean achieved F1 of 0.707965 at budgets 32 and 64.

Top-3 mean at budget 64 also achieved higher ROC-AUC and
average precision than max aggregation, indicating that
fixed-threshold F1 and ranking quality should be considered
separately.

## Finding 6 — Subgroup imbalance and classification bias

The byte-truncated subgroup contains 41 positive and
three negative labels.

At budgets 16, 32 and 64, max aggregation predicted every
commit in this subgroup as positive.

The subgroup achieved F1 of 0.964706, but specificity was
zero. An always-positive classifier achieves the same F1
within this subgroup.

Consequently, high subgroup F1 must not be interpreted as
evidence of reliable vulnerability discrimination.

Patch-size bias, window-count bias and repository-level
confounding require further investigation.

## Computational observations

- Unique inference inputs: 6,446.
- Logical window rows: 12,816.
- Total inference time: 122.7832 seconds.
- Peak allocated GPU memory: 519.7505 MiB.
- Total elapsed time: 152.1895 seconds.

Identical inputs were evaluated using shared scores.
These measurements are not independent deployment
latency benchmarks.

## Limitations

- Development validation results are exploratory.
- Configuration selection may overfit the validation cohort.
- Dataset labels are not independently verified vulnerabilities.
- Window scores are not calibrated localization probabilities.
- Full-patch availability does not guarantee full-patch coverage.
- Byte-truncated subgroup specificity is based on only
  three negative examples.
- Repository-aware uncertainty analysis remains pending.
- No statistical significance claim is made.

## Next research direction

Investigate changed-line coverage and distributed window
selection at matched inference budgets.

Compare contiguous selection with label-independent
distributed and changed-code-aware selection.

Subsequently evaluate repository-aware uncertainty,
score calibration, abstention and adaptive inference budgets.

The independent test allocation must remain sealed until
the final evaluation protocol is frozen.
