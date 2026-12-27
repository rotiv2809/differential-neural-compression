# Experimental protocol

## Primary hypothesis

Derivative information can improve output reconstruction relative to fairly tuned value-only proximal Ridge at the same compressed architecture. A result should survive both a matched-token and a matched-time comparison if practical efficiency is claimed.

## Controls

| Arm | Controlled difference |
| --- | --- |
| Unrecovered pruned model | Measures initial damage |
| 0-Jet proximal Ridge | Strong value-only baseline |
| 1-Jet | Adds exact first derivatives |
| 2-Jet / 3-Jet | Adds higher orders separately |
| Matched randomized derivative features | Separates true tangent information from conditioning; document construction |
| Additional 0-Jet calibration data | Tests equal wall-clock budget |
| AdamW recovery (when relevant) | Match starting point, objective, budget and tuning |

Freeze teacher, architecture, mask, calibration, precision and trainable parameters across compatible arms. Tune lambda and derivative weights separately using identical validation rules and comparable search budgets. Do not tune on test. Report seed-level observations and variability; preserve unfavorable results.

## Data

Use disjoint document-level splits for language-model data where possible. Record dataset and model revisions, tokenization, sequence length, token counts, seeds and duplicate checks. Validate on a context representative of the final test.

## Metrics

- Relative reconstruction error: state the norm and denominator.
- PPL: exp of mean token NLL; state token masking, sequence length and evaluation split.
- Teacher KL: state orientation and averaging; compare on the same tokens.
- Parameter count: separately report FFN, blocks and total parameters.
- Timings: include calibration/gradient/solver costs as applicable, warmup, dtype, device and GPU synchronization.
- Data budget: distinguish unique tokens from tokens processed over repeats.

## Reporting template

| Run ID | Commit | Mask | Method | Seed | Tokens | Validation choice | Test metric | Time | Hardware |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pending | — | — | — | — | — | — | — | — | — |

Predeclare main metrics and acceptance thresholds. Use `results/manifest.csv` for curated artifacts. Do not compare isolated-layer and whole-model runs as equivalent, or publish a leaderboard mixing different models/sparsity/contexts.

## Falsification rules

A derivative advantage does not survive if it disappears after fair regularization tuning, capacity matching, randomized control, or equal-time comparison. If a method wins only at particular layers or budgets, report that scope. A lower held-out derivative error does not by itself establish better perplexity.
