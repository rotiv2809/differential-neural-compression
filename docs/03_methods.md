# Methods and implementation specification

The repository separates established numerical building blocks from the
controlled comparisons performed in E01-E05. A method name is a complete
protocol, including its data split, derivative/value budget, fit objective,
validation rule, and cost accounting.

## Reference modules

| Module | Responsibility | Must not do |
| --- | --- | --- |
| activations.py | Exact and tanh GELU and analytic derivatives | Mix activation definitions |
| jets.py | Values, JVPs and higher directional derivatives | Materialize large dense tensors by default |
| signatures.py | Ratios, recurrence, conditioning and family fitting | Silently divide by zero or claim arbitrary global recovery |
| pruning.py | Return deterministic structured masks and importance estimates | Compare different masks as if they were identical |
| reconstruction.py | Value-only and derivative-aware proximal least squares | Attribute a regularization effect to derivatives without control |
| metrics.py | Consistent relative error, PPL and teacher KL | Mix different splits/contexts or silently change denominator |

## Descriptor and reconstruction taxonomy

E03-B compares D0 normalized function values, D1 normalized Taylor
coefficients, D2 derivative ratios, D3 raw structural signatures $M_n-1$, D4
fitted signature-family parameters, and D5 scale-canonical Taylor coefficients.
Descriptors have separate information budgets: function-value acquisition
does not use the same derivative observations as derivative descriptors.
Normalization is fitted on training data only.

E04 compares vector-valued shared reconstruction methods B0-B5 over a fixed
dictionary. Validation selects configurations; held-out interpolation/off-grid
metrics assess retained support quality. The report distinguishes in-dictionary
and off-grid targets and explicitly reports sharing regimes.

E05 compares:

- M0: dense frozen teacher.
- M1: weight/output-weight structured pruning plus coefficient refitting.
- M2: output-specific OMP.
- M3: deduplicated M2 support.
- M4: output-normalized simultaneous OMP.
- M5: activation-weight/output-weight pruning plus coefficient refitting.

M2/M3 keep identical output coefficients and should be numerically equivalent;
M3 changes only the physical export deduplicating original neurons.
No differential signatures or derivatives are introduced into E05.

For each method, add its purpose, input/output shapes, formula, pseudocode, complexity, assumptions, tests, and source citation. The files are intentionally empty reference stubs until implemented by the author.

## Initial compression workflow

1. Choose a small teacher MLP with fixed weights.
2. Capture teacher values and, for derivative variants, directional derivatives.
3. Select a deterministic neuron mask and freeze it for all recovery methods.
4. Evaluate the pruned model without recovery.
5. Fit the surviving output weights using tuned 0-Jet Ridge.
6. Fit 1/2/3-Jet variants under the same protocol.
7. Evaluate held-out outputs and derivatives separately; report compute cost.
8. GPT-2 work remains outside the completed E01-E05 sequence and is only a
   historical future milestone, not a current implementation target.

## Historical tracks

- Exponential line search: reproduce with Armijo/Wolfe baselines, matched stopping rules and function/gradient evaluations.
- Signature dictionaries: compare component count, DOF, optimization budget and held-out order/functional error separately.
- Grouping and structured pruning: compare against global selection/reconstruction at exact parameter and data budgets.
- Analytic and hybrid recovery: distinguish the actual update rule from the jet feature construction; EMA and AdamW schedules need independent controls.

The primary method to reproduce is the regularized value-only baseline, not the most elaborate historical variant.

## Scientific separation

Established techniques in this repository include Taylor approximation,
Hankel/Prony spectral moments, matrix-pencil-like spectral recovery,
orthogonal matching pursuit, simultaneous matching pursuit, linear least
squares, structured pruning, activation effective rank, and relative-error
metrics. The experimental contribution is the use of those tools in a
preregistered comparison of differential descriptors and shared reconstruction
under explicit budgets.

This is not a claim that the repository invented a new sparse optimizer,
signature, effective-rank measure, or neural-compression algorithm.
