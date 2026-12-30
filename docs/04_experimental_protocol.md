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

## Completed experiments E01–E05

E01 evaluates analytical signatures and numerical stability; E02 compares
spectral and signature identification on two positive exponentials; E03
compares compact signature families with matched Taylor-coefficient fitting,
direct Taylor evaluation and Padé on analytical and heterogeneous functions.
E03-B tests signature descriptors as selectors for shared fixed functional
bases, using train-only descriptor scaling, fixed dictionary atoms, and
held-out transfer. Each has fixed targets, budgets, deterministic seeds,
automated tests and machine-readable results. Their conclusions are limited
to those scalar models and evaluation grids, and do not establish
neural-compression or language-model benefits. See the
[E03 report](../experiments/synthetic/e03_report.md),
[E03-B report and protocol](../experiments/synthetic/e03b_report.md), and
the [consolidated verdicts](05_results_and_limitations.md).

E04 extends functional-basis comparison to vector-valued analytic targets;
E05 evaluates selected original GELU hidden atoms in a frozen 4-24-3 MLP.
E05 uses value-only calibration, fixed teacher weights and output-layer
least-squares recovery. Its dense CPU timing does not estimate a sparse-kernel
speedup. These final demonstrations do not add derivative or signature
features to neural-layer reconstruction. See the
[E04 report](../experiments/synthetic/e04_report.md),
[E05 protocol](../experiments/mlp/e05_protocol.md), and
[E05 report](../experiments/mlp/e05_report.md).

## Publication controls

All current controls use float64 CPU execution or explicit float64/small
synthetic data. Reproduction commands from repository root must use relative
paths and no machine-specific environment assumptions.

An experiment is complete only when its generated output is traceable to a
runner, deterministic configuration, metadata JSON, raw CSV/NPZ results, tests,
and a report. E03/E04/E05 raw numerical outputs are preserved. E04 is not rerun
after the report correction: the corrected Q50 values are calculated from
existing matched-budget CSV rows.

E05 is counted as 15 base teachers (T1/T2/T3 x five seeds), evaluated under
three calibration sizes, not 45 independent teacher models. Matched neuron
caps measure distinct retained original neurons. M2 and M3 differ in physical
support/export width, although M2/M3 predictions are identical. Serialized
model size and estimated sparse arithmetic are theoretical; the measured
single-machine CPU time uses dense PyTorch operations.
