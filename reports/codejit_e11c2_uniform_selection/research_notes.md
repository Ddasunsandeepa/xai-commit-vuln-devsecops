# E11-C2: Uniform Distributed Window Selection

## Objective

Evaluate whether distributing transformer input windows
across full commit patches improves structural coverage
under matched per-commit window-count budgets.

## Experimental protocol

- 323 development validation commits.
- 63 repositories.
- Full-patch tokenization.
- Frozen GraphCodeBERT tokenizer.
- 254 content tokens per window.
- 32-token overlap.
- Candidate stride: 222 tokens.
- Budgets: 1, 2, 4, 8, 16, 32 and 64.
- Contiguous versus deterministic uniform selection.
- Budget one uses the first window for both methods.
- Uniform selection includes the first and last
  candidate windows at larger budgets.
- No label-dependent selection.
- No model inference or retraining.
- Independent test allocation remains sealed.

## Verification

- 70 synthetic selection tests passed.
- Four input integrity checks passed.
- 2,261 contiguous reference comparisons passed.
- Exact per-commit window-count matching passed.
- 4,522 coverage records.
- 2,261 paired comparisons.
- 42 aggregated records.
- 35,844 logical selected-window records.
- Execution time: approximately 32.50 seconds.

## Principal findings

### Pooled changed-line coverage

Uniform selection reduces pooled changed-line coverage
at budget two, but improves it at budgets four and above.

At budget 64, pooled changed-line coverage increases
from 35.2838% to 37.3830%, representing a gain of
2.0992 percentage points.

### Structural diversity

At budget 16, overall mean file coverage increases
from 82.281% to 91.339%.

For the 44 byte-truncated commits, mean file coverage
at budget 64 increases from 50.304% to 80.853%.

Mean hunk coverage in the same subgroup increases
from 47.392% to 68.641%.

### Complete changed-line coverage

Despite improved structural diversity, complete
mapped-line coverage does not consistently improve.

For the byte-truncated subgroup at budget 64,
complete mapped-line coverage decreases from
46.573% to 43.104%.

### Paired commit-level results

At budget two:

- Improved: 76 commits.
- Unchanged: 92 commits.
- Worsened: 155 commits.

At budget eight:

- Improved: 99 commits.
- Unchanged: 168 commits.
- Worsened: 56 commits.

At budget 64:

- Improved: 35 commits.
- Unchanged: 279 commits.
- Worsened: 9 commits.

### Content-token utilization

At budget two, both methods select 633 windows.

Contiguous selection processes 153,772 content tokens,
while uniform selection processes 123,327 content tokens.

Uniform selection therefore processes approximately
19.80% fewer content tokens.

The forced selection of the final, potentially short
candidate window is a plausible contributing factor.
Its causal contribution has not been isolated.

## Interpretation

Uniform selection improves structural breadth more
consistently than changed-line coverage.

These results motivate a content-aware selection
mechanism that explicitly considers marginal
changed-line coverage rather than window position alone.

## Limitations

- Equal window counts do not imply equal token counts,
  computational cost or measured runtime.
- Uniform selections are not necessarily nested.
- Structural coverage does not establish vulnerability
  localization, semantic understanding or classification
  improvement.
- Complete mapped-token coverage across the window union
  does not guarantee jointly visible line context.
- The validation allocation is exploratory.
- No independent generalization claim is established.

## Next experiment

E11-C3 will investigate deterministic greedy selection
based on marginal changed-line coverage using the
same candidate windows and per-commit budgets.

A seeded random selection control and matched-budget
classification evaluation will follow.
