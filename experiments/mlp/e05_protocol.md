# E05 protocol: shared functional reconstruction of a neural layer

## Question and predictions

E05 asks whether joint selection of original hidden-unit functions provides
useful compact reconstruction compared with conventional weight/activation
pruning and independent output-wise selection. It is an engineering
demonstration, not a new compression method. Freeze these predictions before
execution:

1. Clustered hidden units should usually be easier to compress than random
   hidden units.
2. Joint functional selection may beat weight-based pruning in reconstruction
   error.
3. Some joint-selection gains may disappear against activation-aware pruning
   and deduplicated independent selection.
4. Fewer retained neurons need not produce proportionally lower measured
   inference latency when the compact model still uses dense PyTorch ops.
5. Calibration activation effective rank may be associated with reconstruction
   difficulty, but need not predict it reliably.
6. No method is expected to dominate every teacher regime, budget, and test
   distribution.

## Teacher regimes and deterministic inputs

All teachers have input dimension 4, hidden width 24, output dimension 3,
float64 parameters, and the repository `TeacherMLP` with its exact
$x\Phi(x)$ GELU implementation. The model consists of one `nn.Linear` layer,
the repository's elementwise GELU, and one output `nn.Linear`. Teachers are
frozen before creating compressed students.

Five teacher seeds `{0,1,2,3,4}` are used in each regime:

- **T1 random:** the default PyTorch `TeacherMLP` initialization, isolated in
  a CPU RNG fork and seeded per teacher.
- **T2 clustered:** start from that seeded teacher, then replace the 24 first
  layer units with four perturbed copies of each of six original first-layer
  units. Independent Gaussian perturbations with standard deviation 0.015
  are added to copied first-layer weights and biases. The randomly initialized
  output layer is unchanged.
- **T3 trained:** initialize the same teacher by seed and train it on one
  fixed 2,048-point synthetic regression set sampled uniformly from
  `[-1,1]^4`. The three targets are
  $y_1=\sin(x_1)+0.25x_2x_3$,
  $y_2=\tanh(x_2-0.5x_4)+0.1x_1x_3$, and
  $y_3=\cos(x_3+x_4)+0.2x_1x_2$.
  Train with full-batch Adam, learning rate 0.01, and 240 steps. The
  training set is separate from all reconstruction and evaluation inputs.

Each seed uses a deterministic calibration sample of 2,048 points from
`Uniform([-1,1]^4)`; the 128- and 512-point calibration sets are prefixes of
this same sample. Validation and interpolation-test inputs are independent
samples from the same distribution, of sizes 512 and 1,024. OOD inputs are
1,024 independent points from `Uniform([-2,2]^4)`, which has four times the
per-coordinate variance. Split streams are independent of teacher
initialization and are shared across teacher regimes for paired comparisons.

Calibration sizes are `{128,512,2048}` and target keep counts are
`{6,12,18,24}` (25%, 50%, 75%, 100% of the original hidden width). M2/M3
additionally retain options for every per-output OMP support size from 1 to
24 to make union-count and matched-cost selections less grid-coarse. No
calibration noise is added.

## Methods

- **M0:** evaluate the original frozen dense teacher.
- **M1:** rank by $\|w_j\|_2\|V_{:,j}\|_2$, retain the largest scores, and
  refit all output coefficients by calibration least squares.
- **M2:** run normalized-column OMP independently for each centered output;
  fit each support's coefficients by calibration least squares.
- **M3:** deduplicate the M2 supports into a common neuron pool and transfer
  the M2 coefficients. This must preserve predictions to float64 tolerance.
- **M4:** run output-RMS-normalized simultaneous OMP on the centered
  calibration targets, then refit all output coefficients by least squares.
- **M5:** rank by calibration activation RMS times outgoing-weight norm,
  retain the largest scores, and refit all output coefficients by least
  squares.

All methods use the same calibration observations for a given seed and N.
No method changes first-layer parameters of selected neurons, output bias,
activation, optimizer, or regularization. M0 already shares each hidden
activation across all outputs; shared evaluation alone is not claimed as a
new compression mechanism.

## Selection and comparisons

Raw curves include every target keep count and every M2/M3 OMP option.
Matched-count comparisons use the actual number of **distinct original
neurons** in the union of output supports; M2's union count is not mistaken
for its sum of per-output support sizes. M2's unmerged compact export still
records physical duplicated units, so its evaluation and byte costs are
reported separately from M3's deduplicated pool.

For matched retained-neuron caps `{6,12,18,24}`, each method selects the
candidate with the lowest validation global relative error under the cap.
For matched-size and matched-work comparisons, each method's Q25/Q50/Q75
candidate-cost quantiles are computed for the same teacher seed and
calibration size. The common cap is the median of those six method-specific
quantiles, preventing the denser M2/M3 option grid from dominating the pooled
threshold. Each method selects its lowest-validation-error feasible option.
For matched tolerances `{0.01,0.05,0.10}`, each method chooses the smallest
deployable sparse/dense serialized model meeting the validation tolerance;
ties break on estimated work, then validation error. Every selection rule
uses validation only. A no-option condition is retained explicitly.

Paired win rates compare methods on identical teacher seed, calibration
size, budget, and held-out inputs. A win is strictly lower test error; ties
use `isclose(rel_tol=1e-12, abs_tol=1e-15)`. Report in-distribution and OOD
outcomes separately.

## Cost and timing

All parameters are float64, serialized as 8 bytes; sparse indices are int32,
4 bytes each; a compact model header is 16 bytes. Report dense parameters,
sparse nonzero parameters, first/output layer counts, output bias, sparse
indices, dense/sparse serialized bytes, unique retained neurons, physical
neuron copies, activation evaluations, and dense/theoretical sparse MACs.
Compact models are exported as numerical arrays and do not depend on the
teacher object or hidden-weight bank.

CPU inference is timed on 1,024 in-distribution test points with one Torch
CPU thread, 5 warm-up calls and 20 measured calls per exported configuration.
All compact models use standard dense PyTorch matrix multiplication, even
when sparse theoretical costs are also reported. GPU timing is omitted.

## Outputs and reproduction

The runner writes `e05_model_results.csv`, `e05_matched_budgets.csv`,
`e05_paired_comparisons.csv`, `e05_teacher_diagnostics.csv`,
`e05_metadata.json`, `e05_results.json`, `e05_compact_models.npz`, a compact
model index, and seven figures under `results/`. Run from the repository root:

```bash
python -m pytest -q tests/test_e05_neural_reconstruction.py
python -m ruff check experiments/mlp/e05_neural_reconstruction.py tests/test_e05_neural_reconstruction.py
python experiments/mlp/e05_neural_reconstruction.py --smoke
python experiments/mlp/e05_neural_reconstruction.py
```

The CPU sweep is bounded to 15 teachers, 45 teacher/seed/calibration-size
cases, and the listed budgets. E01-E04 outputs are inputs for interpretation
only and are not rewritten.
