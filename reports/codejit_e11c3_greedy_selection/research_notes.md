# E11-C3: Changed-Code-Aware Greedy Window Selection

## Objective

Evaluate whether structure-aware greedy selection improves
changed-code visibility compared with contiguous and uniform
selection under matched per-commit window budgets.

## Experimental design

- Frozen development-validation cohort: 323 commits.
- Repository count: 63.
- Window budgets: 1, 2, 4, 8, 16, 32 and 64.
- Shared first-window anchor.
- Identical candidate window construction.
- No model training or inference.
- Independent held-out test remained sealed.

## Proposed mechanism

The greedy selection policy prioritizes:

1. Newly reached changed lines.
2. Newly reached hunks.
3. Newly reached files.
4. Newly reached content tokens.
5. Lowest candidate index for deterministic tie-breaking.

## Verification

- Five regression tests passed.
- Eight synthetic greedy tests passed.
- 100 randomized brute-force cases passed.
- Matched per-commit window counts verified.
- Nested coverage verified.
- Greedy trace coverage parity verified.
- Budget-one parity verified.
- Exhausted-candidate parity verified.
- Shared window input hash parity verified.

## Principal findings

Greedy selection improved pooled partial changed-line
coverage over both reference strategies at every evaluated
budget above one window.

At 8 windows:

- Contiguous: 8.3790%.
- Uniform: 9.2780%.
- Greedy: 14.5890%.

At 16 windows:

- Contiguous: 14.7188%.
- Uniform: 16.0991%.
- Greedy: 22.8284%.

At 64 windows:

- Contiguous: 35.2838%.
- Uniform: 37.3830%.
- Greedy: 44.8250%.

Greedy selection with an eight-window budget achieved
nearly equivalent pooled changed-line coverage to
contiguous selection with a sixteen-window budget.

No evaluated commit experienced reduced partial
changed-line coverage relative to either reference
method at any evaluated budget.

This is an empirical observation, not a general
mathematical guarantee.

## Large-commit subgroup

For the 44 byte-truncated commits, mean partial
changed-line coverage at 64 windows was:

- Contiguous: 46.6581%.
- Uniform: 48.7477%.
- Greedy: 64.1327%.

The greedy improvement over contiguous selection
was approximately 17.4746 percentage points.

## Trade-offs

Uniform selection achieved better hunk and file
coverage at several budgets.

This reflects the greedy policy's prioritization
of changed-line visibility.

Matched window counts do not imply identical
processed token counts or inference runtime.

## Execution

Membership and selection: 4.4815 seconds.
Total structural experiment: 33.3995 seconds.

Selection timing excludes parsing and tokenization.

## Implementation correction

The first attempt failed when interval sorting
compared Python lists with tuples.

The correction sorts intervals using numeric
start and end boundaries.

The original implementation and correction audit
are preserved in the debug directory.

The experimental objective and protocol were unchanged.

## Limitations

- Greedy selection is not globally optimal.
- Partial line visibility is not vulnerability localization.
- Structural coverage does not establish semantic understanding.
- Classification improvement has not yet been demonstrated.
- Runtime measurements are not production inference benchmarks.
- The results are exploratory development-validation findings.
- Novelty relative to published methods requires literature review.

## Next experiment

Evaluate classification performance using the frozen
GraphCodeBERT checkpoint and matched selection budgets.

Compare contiguous, uniform and greedy strategies,
including a seeded random control if feasible.

Evaluate discrimination, classification errors,
aggregation strategies and computational workload
without accessing the independent held-out test.
