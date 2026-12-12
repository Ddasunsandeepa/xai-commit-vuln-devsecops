# E11-D3 — Reliability-Aware Calibration and Selective Prediction

## Objective

Investigate whether post-hoc probability calibration and
confidence-based abstention improve the reliability of
budget-constrained commit-level vulnerability classification.

## Experimental configuration

- Dataset: frozen CodeJIT development validation cohort.
- Commits: 323.
- Repositories: 63.
- Positive research labels: 164.
- Negative research labels: 159.
- Transformer: frozen GraphCodeBERT code-only checkpoint.
- Selection: changed-code-aware greedy selection.
- Maximum window budget: eight.
- Aggregation: maximum.
- Classification threshold: 0.5.
- Calibration: five repository-grouped cross-fitting folds.
- Repository overlap: zero.
- Calibrators fitted: 15.
- No transformer retraining or new transformer inference.
- Independent held-out test remained sealed.

## Overall results

| Method | Brier | Log loss | ECE | F1 | Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 0.205900 | 0.600954 | 0.093470 | 0.740331 | 0.817073 | 0.402516 |
| Sigmoid | 0.201385 | 0.592496 | 0.061480 | 0.723032 | 0.756098 | 0.345912 |
| Isotonic | 0.206796 | 0.707661 | 0.069208 | 0.699708 | 0.731707 | 0.371069 |
| Window-aware | 0.200479 | 0.593054 | 0.070019 | 0.737143 | 0.786585 | 0.358491 |

## Finding 1: Window-aware calibration

Window-aware calibration achieved the lowest pooled
out-of-fold Brier score.

Relative Brier reduction: 2.633021%.

False positive rate decreased by 4.402516 percentage points.

F1 decreased by 0.318863 percentage points, and recall
decreased by 3.048780 percentage points.

The improvement is modest and does not establish statistical
superiority or elimination of structural confounding.

## Finding 2: Sigmoid calibration

Sigmoid calibration achieved the lowest ECE and log loss.

However, F1 decreased by 1.729942 percentage points and
recall decreased by 6.097561 percentage points.

Calibration quality and classification quality are distinct.

## Finding 3: Isotonic calibration

Isotonic calibration reduced ECE but worsened Brier score,
log loss, F1 and ROC-AUC relative to raw scores.

Possible calibration overfitting is a hypothesis, not an
established causal explanation.

## Finding 4: Structural reliability differences

| Patch-size band | Raw Brier | Sigmoid Brier | Window-aware Brier |
|---|---:|---:|---:|
| <=8 KiB | 0.244080 | 0.228945 | 0.227065 |
| 8-32 KiB | 0.173947 | 0.177999 | 0.182376 |
| 32-128 KiB | 0.076744 | 0.107885 | 0.104291 |
| >128 KiB | 0.060052 | 0.098644 | 0.092084 |

The pooled Brier improvement was not uniform across
patch-size groups.

Sigmoid and window-aware calibration improved the smallest
patch-size group but worsened the three larger groups.

Label composition and subgroup sample sizes must be
considered when interpreting these differences.

## Finding 5: Selective prediction

At an illustrative confidence threshold of 0.80:

| Method | Accepted | Review | Selective risk | Auto FN | Auto FP |
|---|---:|---:|---:|---:|---:|
| Raw | 116 | 207 | 0.198276 | 8 | 15 |
| Sigmoid | 64 | 259 | 0.218750 | 10 | 4 |
| Isotonic | 86 | 237 | 0.232558 | 9 | 11 |
| Window-aware | 62 | 261 | 0.225806 | 12 | 2 |

Calibration did not uniformly improve selective risk at
the same nominal confidence threshold.

Comparisons at equal confidence thresholds do not imply
comparisons at equal automated coverage.

High-confidence predictions can still be incorrect.

At confidence 0.95, window-aware calibration accepted
one commit, which was incorrectly classified.

At confidence 0.90, window-aware calibration accepted
five commits, with three errors.

These estimates have very small denominators and should
not be interpreted as stable population error rates.

## DevSecOps implications

The framework should distinguish:

1. Positive research-label prediction scores.
2. Probability calibration.
3. Structural input visibility.
4. Prediction uncertainty and decision risk.
5. Human-review requirements.

Calibration alone does not establish that a commit is safe.

The results support investigating reliability-aware advisory
decisions rather than unrestricted automated commit clearance.

## Limitations

- Development-only evaluation.
- Previously selected transformer configuration.
- Calibration against imperfect research labels.
- No independent confirmation of calibration improvement.
- No repository-clustered uncertainty intervals for D3.
- Equal-width ECE estimates are sensitive to binning.
- Small subgroup and high-confidence sample sizes.
- Window-aware calibration may exploit structural associations.
- No production prevalence or human-review cost model.
- No guarantee of reviewer correctness.
- No deployment threshold selected.
- No final calibrator fitted for deployment.

## Next steps

Investigate paired repository-clustered uncertainty,
coverage-matched selective prediction, and asymmetric
security decision policies.

Freeze the final candidate and evaluation protocol before
accessing the independent held-out dataset.
