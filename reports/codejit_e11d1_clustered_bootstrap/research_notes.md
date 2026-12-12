# E11-D1: Repository-Clustered Statistical Robustness

## Research objective

Evaluate whether the observed improvement of the proposed
changed-code-aware greedy window selection strategy over
contiguous selection is robust to repository-level resampling
and individual repository removal.

## Experimental design

- Dataset: CodeJIT development validation cohort.
- Commits: 323.
- Repositories: 63.
- Positive labels: 164.
- Negative labels: 159.
- Source experiment: E11-C4.
- Source Git commit:
  00c91cb9ef276c99360acbc424efe118143d8a4e
- Frozen transformer predictions.
- No model retraining.
- No additional model inference.
- Independent held-out test remained sealed.

## Statistical methodology

A paired repository-clustered bootstrap was performed using
10,000 replicates and random seed 42.

Each replicate sampled 63 repositories with replacement,
retaining all commits belonging to each sampled repository
with their corresponding sampling multiplicities.

Identical repository multiplicities were used for all compared
configurations.

The estimand was the difference between commit-weighted
performance metrics. Confidence intervals were calculated
using the 2.5th and 97.5th bootstrap percentiles.

The primary comparison was greedy versus contiguous
selection at a maximum budget of eight windows, maximum
score aggregation and a fixed classification threshold of 0.5.

The statistical protocol was frozen before bootstrap
execution but after observing E11-C4 development results.
Consequently, the analysis remains development-stage
evidence rather than independent confirmatory validation.

## Verification

- All source fingerprints passed.
- Synthetic weighted metric tests passed.
- Weighted versus replicated observation checks passed.
- Historical metric parity passed.
- Independent Scikit-learn bootstrap metric checks passed.
- Budget-one equivalence passed.
- All 10,000 primary bootstrap replicates were valid.
- Execution completed successfully.

## Primary findings

Greedy selection improved F1 by 2.166854 percentage points
relative to contiguous selection.

The repository-clustered 95% percentile confidence interval
was [0.744046, 3.771891] percentage points.

The bootstrap difference was positive in 99.84% of replicates,
zero in 0.06%, and negative in 0.10%.

The primary interval excluded zero, supporting a positive
difference under the repository-bootstrap assumptions.

## Secondary metric findings

At eight windows, greedy versus contiguous selection:

- Accuracy difference: +2.1672 percentage points.
- Precision difference: +1.5229 percentage points.
- Recall difference: +3.0488 percentage points.
- F1 difference: +2.1669 percentage points.
- MCC difference: +0.045812 raw units.
- ROC-AUC difference: +1.4880 percentage points.
- Average precision difference: +1.8731 percentage points.

The accuracy, precision, recall, F1 and MCC intervals
excluded zero.

ROC-AUC and average precision intervals included zero.
Improved ranking performance therefore remains uncertain.

Secondary intervals are exploratory and unadjusted for
multiple comparisons.

## Alternative selection controls

At the eight-window budget:

- Contiguous: +2.1669 pp, CI [0.7440, 3.7719].
- Uniform: +0.8091 pp, CI [-0.5124, 2.1972].
- Random seed 42: +2.0551 pp, CI [0.8000, 3.4364].
- Random seed 123: +1.8568 pp, CI [0.7466, 2.9494].
- Random seed 2026: +2.4078 pp, CI [0.6357, 4.3404].

Greedy selection showed positive intervals against
contiguous selection and the three evaluated random controls.

Superiority over uniform selection was not established
by the corresponding confidence interval.

## Window-budget sensitivity

Observed F1 differences in percentage points:

- Budget 1: 0.0000.
- Budget 2: +3.0814.
- Budget 4: +3.0403.
- Budget 8: +2.1669.
- Budget 16: +0.3454.
- Budget 32: 0.0000.
- Budget 64: 0.0000.

The eight-window comparison provided the clearest positive
interval among the evaluated budgets.

At budgets 32 and 64, observed F1 differences were zero.
This does not imply identical structural coverage or scores.

Eight windows remain the development-selected candidate
operating budget, pending subsequent reliability analysis
and independent evaluation.

## Repository-level robustness

Nine classification changes occurred across nine repositories.

- Errors corrected: 8.
- Errors introduced: 1.
- False negatives recovered: 5.
- False positives corrected: 3.
- True positives lost: 0.
- False positives introduced: 1.

All 63 leave-one-repository-out analyses retained a
positive F1 difference.

Minimum remaining improvement: +1.8258 percentage points.
Maximum remaining improvement: +2.3774 percentage points.

The most influential repository was aawc___unrar.

These findings suggest that the observed improvement
was not dependent on any single validation repository.

## Research contribution

The analysis provides repository-aware empirical evidence
supporting the proposed structural window selection method
under a constrained inference-window budget.

The contribution is the evaluated selection strategy and
its integration into an explainable, reliability-aware
commit-level vulnerability intelligence framework.

It does not establish that multi-window inference,
greedy optimization or repository-clustered bootstrapping
are themselves novel algorithms.

## Limitations

1. The cohort has already been used for development decisions.
2. Repository clusters are assumed to be suitable resampling
   units; cross-repository dependence may remain.
3. Repository sizes are unequal.
4. Dataset labels are imperfect vulnerability-related proxies.
5. Secondary comparisons are not multiplicity-adjusted.
6. Positive bootstrap fractions are descriptive stability
   measures, not formal p-values or posterior probabilities.
7. Structural coverage is not vulnerability localization.
8. Patch-size and window-count confounding remain unresolved.
9. Calibration and abstention policies remain unevaluated.
10. End-to-end latency and computational cost improvements
    have not been established by this experiment.
11. Independent held-out generalization remains unverified.

## Next experiments

E11-D2: Patch-size, window-count and structural-coverage
confounding analysis, including repository-grouped
size-only baseline classifiers.

E11-D3: Leakage-aware calibration, selective prediction,
uncertainty and abstention policy evaluation.
