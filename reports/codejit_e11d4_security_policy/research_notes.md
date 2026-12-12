# E11-D4: Security-aware decision policies and calibration uncertainty

## Objective

Evaluate whether calibration and structural visibility requirements
improve the reliability of commit-level vulnerability intelligence
under selective and asymmetric security decision policies.

## Experimental scope

- Development validation cohort: 323 commits.
- Repository clusters: 63.
- Positive research labels: 164.
- Negative research labels: 159.
- Existing frozen out-of-fold development predictions.
- Raw, sigmoid, isotonic and window-aware scoring methods.
- 10,000 paired repository-clustered bootstrap replicates.
- No new transformer inference or retraining.
- No threshold optimization.
- No deployment policy selected.
- Independent held-out test remained sealed.

## Verification

All reported input integrity, synthetic self-test, historical
metric parity, coverage matching and visibility policy invariant
checks passed.

The maximum historical metric discrepancy was approximately
2.22e-16, consistent with floating-point rounding.

## Finding 1: Calibration uncertainty

The primary metric was the Brier score.

| Method | Brier score | Difference from raw | 95% CI |
|---|---:|---:|---|
| Raw | 0.205900 | Reference | Not applicable |
| Sigmoid | 0.201385 | -0.004515 | [-0.013577, 0.004628] |
| Isotonic | 0.206796 | +0.000896 | [-0.010539, 0.012575] |
| Window-aware | 0.200479 | -0.005421 | [-0.014947, 0.003729] |

All three paired Brier score confidence intervals included zero.

Although sigmoid and window-aware calibration reduced the
observed Brier score, statistically established superiority
over raw scores was not demonstrated.

Bootstrap uncertainty is conditional on fixed out-of-fold
predictions and does not incorporate the full uncertainty of
transformer training or calibrator refitting.

## Finding 2: Classification trade-offs

At the fixed classification threshold of 0.5:

| Method | F1 | Recall | False-positive rate |
|---|---:|---:|---:|
| Raw | 0.740331 | 0.817073 | 0.402516 |
| Sigmoid | 0.723032 | 0.756098 | 0.345912 |
| Isotonic | 0.699708 | 0.731707 | 0.371069 |
| Window-aware | 0.737143 | 0.786585 | 0.358491 |

Sigmoid calibration reduced the false-positive rate but also
reduced recall, with both paired intervals excluding zero.

Isotonic calibration showed deterioration in F1, recall and
log loss, with paired intervals excluding zero.

Secondary metric comparisons are exploratory and unadjusted
for multiple comparisons.

## Finding 3: Coverage-matched selective prediction

At 50% target automated coverage, all methods accepted
162 commits.

| Method | Selective risk | Expected FN | Expected FP |
|---|---:|---:|---:|
| Raw | 0.22840 | 12 | 25 |
| Sigmoid | 0.22222 | 20 | 16 |
| Isotonic | 0.24339 | 23.429 | 16 |
| Window-aware | 0.20370 | 17 | 16 |

Window-aware calibration reduced total accepted errors from
37 to 33 relative to raw scores, but increased accepted
false negatives from 12 to 17.

Raw scores produced fewer expected false negatives than the
calibrated methods at nearly all evaluated coverage levels.
Isotonic at 20% coverage was the exception.

Fractional acceptance of tied confidence scores was used
where necessary to match coverage. Fractional error counts
represent expectations under boundary tie handling, rather
than literal fractional commits.

Minimizing overall selective risk does not necessarily
minimize security-sensitive errors.

## Finding 4: Illustrative asymmetric decision policy

The illustrative low-risk and alert thresholds were
0.20 and 0.80, respectively.

| Method | Low-risk | Review | Alert | Positive low-risk |
|---|---:|---:|---:|---:|
| Raw | 34 | 207 | 82 | 8 |
| Sigmoid | 39 | 259 | 25 | 10 |
| Isotonic | 25 | 237 | 61 | 9 |
| Window-aware | 46 | 261 | 16 | 12 |

Adding complete changed-line visibility requirements from
25% to 100% produced no decision changes under this policy.

All low-risk assignments already satisfied complete
changed-line visibility of 100%.

These thresholds are illustrative and were not selected
as a deployment policy.

## Finding 5: Full visibility policy grid

The post-hoc descriptive inspection examined all 2,560
full-cohort visibility-gated policy configurations.

- 736 configurations produced additional reviews (28.75%).
- 336 prevented at least one positive low-risk assignment
  (13.125%).
- 400 produced additional reviews without preventing a
  positive low-risk assignment.
- 1,824 produced no decision changes.

Per visibility feature, the following results were observed:

| Method | Evaluated | Affected | Positive prevention |
|---|---:|---:|---:|
| Raw | 320 | 80 | 24 |
| Sigmoid | 320 | 128 | 48 |
| Isotonic | 320 | 160 | 96 |
| Window-aware | 320 | 0 | 0 |

Maximum additional reviews were 5, 10, 12 and 0 for raw,
sigmoid, isotonic and window-aware scores, respectively.

Maximum positive low-risk assignments prevented were
1, 2, 2 and 0, respectively.

Policy configurations are not independent observations.
Different alert thresholds and visibility features can
produce identical gate effects.

The visibility gate has limited, policy-dependent
incremental utility.

## Finding 6: Structural associations

Post-hoc Spearman correlations across the development
cohort were:

| Method | Complete visibility | Patch bytes | Candidate windows |
|---|---:|---:|---:|
| Raw | -0.665293 | 0.759131 | 0.747376 |
| Sigmoid | -0.657681 | 0.752124 | 0.739059 |
| Isotonic | -0.623910 | 0.712072 | 0.696870 |
| Window-aware | -0.731489 | 0.835137 | 0.826595 |

Associations persisted within both research-label groups.

Positive-labelled commits had substantially larger
patches, more candidate windows and lower complete
changed-line visibility on average.

These observations suggest potential structural
confounding and shortcut dependence, but do not establish
causal relationships.

## Finding 7: Structural visibility is not security assurance

At the 0.40 low-risk threshold, window-aware calibration
assigned 107 commits to low risk.

All 107 satisfied 100% complete changed-line visibility.
However, 26 carried positive research labels.

Complete structural visibility measures the availability
of mapped changed-code evidence, not correct semantic
interpretation, vulnerability localization or software safety.

## Implications for the proposed framework

The framework should expose predictive scores, structural
visibility, uncertainty and explanation evidence as
distinct indicators.

Calibration should not automatically be interpreted as
improved security performance.

Low-risk advisories must not be presented as proof that
a commit is safe.

Human-review requirements should consider asymmetric
error consequences and operational workload.

No final calibrator or deployment policy is selected
by this experiment.

## Threats to validity

- Research labels are imperfect proxies for vulnerability
  contribution and do not establish actual exploitability.
- The development cohort is not representative of the
  prevalence of vulnerable commits in production.
- Structural characteristics differ between label groups.
- Confidence intervals are conditional on fixed predictions.
- Secondary comparisons are exploratory and unadjusted.
- Policy-grid configurations are not independent samples.
- Post-hoc associations do not establish causality.
- Complete visibility does not establish semantic understanding.
- Expected selective errors depend on boundary tie handling.
- Human-review outcomes and production costs were not measured.
- Independent held-out generalization remains unevaluated.

## Reproducibility

Primary analysis:
src/analyze_codejit_e11d4_security_policy.py

Figure generation:
src/plot_codejit_e11d4_results.py

The original protocol, execution lock, summary and output
fingerprints are preserved without modification.

Additional diagnostic CSV files preserve post-hoc descriptive
inspections of the existing development predictions and
policy-grid results.

All six generated figures are retained.

## Status

E11-D4 development analysis completed.

Next step: freeze the final candidate configurations and
independent evaluation protocol before accessing any
held-out test evidence.
