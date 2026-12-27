# Methods and implementation specification

## Reference modules

| Module | Responsibility | Must not do |
| --- | --- | --- |
| activations.py | Exact and tanh GELU and analytic derivatives | Mix activation definitions |
| jets.py | Values, JVPs and higher directional derivatives | Materialize large dense tensors by default |
| signatures.py | Ratios, recurrence, conditioning and family fitting | Silently divide by zero or claim arbitrary global recovery |
| pruning.py | Return deterministic structured masks and importance estimates | Compare different masks as if they were identical |
| reconstruction.py | Value-only and derivative-aware proximal least squares | Attribute a regularization effect to derivatives without control |
| metrics.py | Consistent relative error, PPL and teacher KL | Mix different splits/contexts or silently change denominator |
| profiling.py | Timing, device and memory accounting | Compare unsynchronized GPU timings to synchronized CPU timings |

For each method, add its purpose, input/output shapes, formula, pseudocode, complexity, assumptions, tests, and source citation. The files are intentionally empty reference stubs until implemented by the author.

## Initial compression workflow

1. Choose a small teacher MLP with fixed weights.
2. Capture teacher values and, for derivative variants, directional derivatives.
3. Select a deterministic neuron mask and freeze it for all recovery methods.
4. Evaluate the pruned model without recovery.
5. Fit the surviving output weights using tuned 0-Jet Ridge.
6. Fit 1/2/3-Jet variants under the same protocol.
7. Evaluate held-out outputs and derivatives separately; report compute cost.
8. Only after numerical parity, move to the GPT-2 protocol.

## Historical tracks

- Exponential line search: reproduce with Armijo/Wolfe baselines, matched stopping rules and function/gradient evaluations.
- Signature dictionaries: compare component count, DOF, optimization budget and held-out order/functional error separately.
- Grouping and structured pruning: compare against global selection/reconstruction at exact parameter and data budgets.
- Analytic and hybrid recovery: distinguish the actual update rule from the jet feature construction; EMA and AdamW schedules need independent controls.

The primary method to reproduce is the regularized value-only baseline, not the most elaborate historical variant.
