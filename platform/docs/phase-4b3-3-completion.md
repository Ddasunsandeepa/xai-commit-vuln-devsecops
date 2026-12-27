# Phase 4B.3.3 completion — 27 December 2026

The six authoritative `e12-original-v1` transformer candidates passed development compatibility verification on their respective reviewed Kaggle Tesla T4 profiles. The host rechecked all six approval and receipt chains and reran the six numerical comparisons against the original frozen development predictions. Each candidate reproduced 323 scores exactly. The total is 1,938 verified candidate-commit predictions and 1,938 exact matches across the same 323 commits in 63 repositories.

| Candidate | Profile | Exact matches | Maximum absolute error | Disagreements |
|---|---|---:|---:|---:|
| graphcodebert_code | H.2 | 323 | 0 | 0 |
| graphcodebert_combined | Session 2 | 323 | 0 | 0 |
| graphcodebert_message | Session 3 | 323 | 0 | 0 |
| codebert_code | Session 4 | 323 | 0 | 0 |
| codebert_combined | Session 4 | 323 | 0 | 0 |
| codebert_message | Session 4 | 323 | 0 | 0 |

The external `kaggle-t4-compatibility-v1/six-candidate-compatibility-summary.json` has SHA-256 `fe63cf7e477010e1ed90e30ba0ee44131bcbdd83d2252c50dd2fd622097614f9`. It binds each checkpoint, environment, native reference, semantic payload, policy, approval, export, verification summary and host comparison. See the [candidate matrix](phase-4b3-3-authoritative-transformer-runtime.md) and [session-4 runbook](phase-4b3-3-codebert-code-session4.md).

The local GTX 1650 Max-Q replay for graphcodebert_code remains a failed numerical verification. It had 117 differences above 0.0001, maximum error 0.000651896 and zero classification disagreements. Its receipt SHA-256 is `83971c2a2e1b60b870342f8bcf7bd42eebfbe97bd0f2e694ee052114f7f314f9`. The T4 results establish compatibility only for the reviewed profiles. Cross-device numerical equivalence remains unverified.

## Phase 4B.3.4 readiness

The transformer development verification prerequisite is complete. Before enabling an inference provider, review the intended deployment runtime and its isolation, verify its exact artifact and dependency bindings, and repeat compatibility and resource checks on that target. Validate bounded worker execution, routing and unavailable states, tenant isolation, audit logging, failure handling and deployment controls. Conventional baselines, structural inference and calibration have separate verification requirements. Production inference remains disabled pending separate approval.
