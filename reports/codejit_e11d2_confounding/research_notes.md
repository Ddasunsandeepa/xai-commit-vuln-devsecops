# E11-D2: Structural Confounding and Aggregation Diagnostics

## Objective

Investigate whether structural patch characteristics provide
predictive information independently of source-code semantics,
and examine the reliability implications of multi-window
score aggregation.

## Experimental design

- Development validation cohort: 323 commits from 63 repositories.
- Labels: 164 positive and 159 negative.
- Five repository-isolated cross-validation folds.
- Selected fold seed: 98.
- Fold allocation selected using class and size balance only.
- No classifier performance used for fold selection.
- Four lightweight fitted classifiers and one constant baseline.
- Twenty lightweight classifier fits.
- Standardization performed within training folds.
- Frozen transformer predictions reused from E11-C4.
- Primary transformer comparison: eight windows, maximum aggregation.
- Classification threshold: 0.5.
- No transformer retraining or new transformer inference.
- Independent held-out test remained sealed.

## Finding 1: Structural associations

Positive-labelled commits have a median patch size of
10,708.5 bytes compared with 1,650 bytes for negatives.

The median candidate-window count is 21.5 for positives
and 4 for negatives.

Patch size and candidate-window count are highly correlated
(Spearman rho = 0.993965).

Raw patch-size ROC-AUC is 0.779069.
Raw candidate-window-count ROC-AUC is 0.776404.

These are descriptive associations, not causal evidence.

## Finding 2: Structural-only baselines

Pooled out-of-fold F1:

- Window-count logistic regression: 0.698718.
- Patch-size logistic regression: 0.695925.
- Combined structural logistic regression: 0.691824.
- Always-positive baseline: 0.673511.
- Structural random forest: 0.655844.

The proposed greedy GraphCodeBERT configuration achieves
F1 = 0.740331, exceeding the strongest structural F1
baseline by approximately 4.16 percentage points.

However, patch-size logistic regression achieves higher
ROC-AUC (0.772358) and average precision (0.783959)
than greedy GraphCodeBERT (0.763116 and 0.769295).

The proposed approach is therefore not uniformly superior
across all evaluation metrics.

## Finding 3: Size-conditional performance

Greedy minus contiguous F1 differences:

- <=8 KiB: 0.00 percentage points (211 commits).
- 8-32 KiB: +5.86 percentage points (68 commits).
- 32-128 KiB: +1.69 percentage points (32 commits).
- >128 KiB: 0.00 percentage points (12 commits).
- Overall: +2.17 percentage points.

The 8-32 KiB group also shows the largest mean partial
changed-line coverage improvement: 24.39 percentage points.

Overall mean partial changed-line coverage improves by
9.48 percentage points.

Mean complete changed-line coverage improves by
8.38 percentage points.

Greedy selection uses approximately 5.54 fewer input
tokens per commit on average at the primary budget.

Greater structural visibility does not necessarily
produce better classification.

## Finding 4: Paired classification transitions

At eight windows, compared with contiguous selection:

- Five false negatives recovered.
- Three false positives corrected.
- Zero true positives lost.
- One false positive introduced.

Net increase: seven correct classifications.

## Finding 5: Maximum aggregation reliability

Between budgets one and 64:

- Recall increases from 56.71% to 82.32%.
- False positive rate increases from 22.01% to 43.40%.
- Mean negative-labelled score increases from
  0.342647 to 0.484441.

At the primary eight-window budget, greedy maximum
aggregation achieves recall of 81.71% and a false
positive rate of 40.25%.

Maximum aggregation increases opportunities for high
window scores. Observed score inflation does not
independently identify a causal window-count effect.

## Implications for the proposed framework

The framework should not interpret raw aggregated
transformer scores as calibrated vulnerability probabilities.

A reliability-aware decision layer is motivated by:

1. Strong structural-only predictive baselines.
2. Potential structural confounding.
3. Aggregation-dependent false positive inflation.
4. Uneven benefits across patch-size groups.
5. The operational cost of unnecessary DevSecOps alerts.

E11-D3 will investigate calibration and selective prediction
using development data before any independent evaluation.

## Threats to validity

- Development validation results are not independent test results.
- Transformer configurations have been studied on this cohort.
- Structural baselines use repository-grouped out-of-fold evaluation.
- These comparisons do not establish causal semantic reliance.
- Patch size and window count are highly redundant.
- Pooled out-of-fold scores originate from different fitted models.
- Commit-level association p-values ignore repository dependence.
- The two largest patch-size bands contain only two and one
  negative examples respectively.
- High subgroup F1 can reflect class imbalance.
- Structural visibility is not vulnerability localization.
- Research labels are not independently verified vulnerability
  ground truth for every commit.
- No production prevalence, calibration or deployment claims
  are established.

## Status

E11-D2 analysis completed.
Historical metric parity and output integrity passed.
Independent held-out test remained sealed.
