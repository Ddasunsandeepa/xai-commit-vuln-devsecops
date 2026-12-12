# E11-C1: Changed-Line Coverage Analysis

## Objective

Quantify the structural input visibility of contiguous
multi-window transformer inference under capped and
full-patch preprocessing.

## Experimental allocation

- 323 development validation commits.
- 63 repositories.
- Frozen GraphCodeBERT tokenizer.
- 254 content tokens per window.
- 32-token overlap.
- Window budgets: 1, 2, 4, 8, 16, 32 and 64.
- No model inference or retraining.
- Independent test allocation remains sealed.

## Verification

- All validation commits processed.
- Zero parser failures.
- Tokenizer offset ID parity passed.
- E11-B2 aggregate window workload parity passed.
- 4,522 commit-level coverage records.
- 42 aggregated coverage records.

## Structural inventory

- Total changed lines: 122,937.
- Added lines: 80,375.
- Deleted lines: 42,562.
- Empty changed lines: 9,444.

## Principal findings

1. Single-window full-patch inference reaches a mean
   of 23.935% of mapped changed lines per commit and
   1.053% of pooled mapped changed lines.

2. At 16 windows, mean partial changed-line coverage
   reaches 77.783%, while pooled coverage is 14.719%.

3. At 64 windows, mean partial changed-line coverage
   reaches 92.701%, while pooled coverage is 35.284%.

4. The 44 byte-truncated commits remain particularly
   challenging. At 64 full-patch windows, their mean
   coverage is 46.658% and pooled coverage is 20.400%.

5. Removing the byte cap produces no reported
   structural coverage difference through 32 windows.
   At 64 windows, pooled coverage increases from
   34.773% to 35.284%.

## Interpretation

The divergence between mean per-commit coverage and
pooled changed-line coverage highlights the influence
of commit size on structural input visibility.

Increasing the number of contiguous windows improves
coverage but leaves substantial changed-code regions
unreached, particularly in larger commits.

These findings motivate non-contiguous and
structure-aware window selection under matched
computational budgets.

## Limitations

Coverage is a measurement of input visibility, not
vulnerability localization or semantic understanding.

Empty and unmapped content lines are excluded from
mapped-token coverage denominators.

Complete coverage refers to mapped content tokens
being selected across the window union. It does not
guarantee that the complete line is jointly observed
within a single window.

Capped and full-patch tokenizations may differ near
the byte boundary. Cross-mode token-count ratios are
not exact token-position alignment measurements.

Aggregate window workload parity does not independently
establish per-window token ID parity with E11-B2.

No classification improvement is established by E11-C1.

Binary changes and non-hunk metadata are not counted
as changed text lines.

The findings are exploratory development-validation
results and are not independent test estimates.

## Next experiment

Compare contiguous, uniform distributed, seeded random
and changed-code-aware selection strategies using
matched per-commit window budgets.
