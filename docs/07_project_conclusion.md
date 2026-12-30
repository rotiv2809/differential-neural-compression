# Differential Signatures and Shared Functional Reconstruction: A Controlled Experimental Study — Project Conclusion

## Status and original motivation

The project began with a practical question: can local derivative information
and differential signatures help characterize functions, choose compact
representations, or recover neural layers beyond value-only methods at
comparable information, storage, and computation budgets? The experimental
sequence is complete at E05. This is completion of the controlled research
demonstrations, not completion of the separate CUDA, GPT-2, licensing, or
release roadmap items. No further experiment is planned in this sequence.

The primary conclusion is cautious: signatures can encode useful structural
patterns and selected joint reconstructions can help in controlled cases,
but the evidence does not establish a general signature-based basis-selection
advantage, a universal neural-compression improvement, or an inference
speedup.

## Mathematical development

For a scalar function at $x_0$, the experiments use raw derivatives
$s_n=f^{(n)}(x_0)$, Taylor coefficients $c_n=s_n/n!$, adjacent ratios
$R_n=s_{n+1}/s_n$, and structural signatures

$$
M_n=\frac{s_ns_{n+2}}{s_{n+1}^2}.
$$

Under $s_n\mapsto A\lambda^n s_n$, $M_n$ is unchanged wherever defined.
This invariance removes amplitude and input-scale information; it does not
make transformed functions functionally equivalent. Distinct-rate
exponentials provide a direct counterexample. E03-B compared the signature
with scale-canonical Taylor coefficients
$c_n/(s_0R_0^n)$, which remove the same degrees of freedom without adjacent
nonlinear ratios.

For a fixed function dictionary, if $k_i(\epsilon)$ is the least support size
for output $i$ under the same fixed dictionary and tolerance and
$K_{\rm shared}(\epsilon)$ is the optimal minimum shared-pool size,
then

$$
\max_i k_i(\epsilon)\le K_{\rm shared}(\epsilon)\le\sum_i k_i(\epsilon).
$$

The bounds concern true minima, not greedy OMP solutions. Output-function
rank, number of atoms, active coefficients, serialized size, and
approximation error are distinct quantities.

For a one-hidden-layer GELU network, every hidden neuron is itself a
multivariate functional atom. The network already computes and shares each
hidden activation across output channels; selecting a smaller set is the
compression question, not sharing alone. E05 fixes the teacher's hidden
weights and refits only its output coefficients from calibration values.

## Purpose and findings by experiment

| Experiment | Question and control | Measured conclusion |
| --- | --- | --- |
| E01 | Analytical signature identities, transformations, and finite-precision limitations | Algebraic controls agree; signal loss and ill-conditioning appear near coincident modes and singular denominators. No reconstruction advantage was tested. |
| E02 | Signature parameter identification versus spectral methods and matched derivative fitting | Some individual noise slices favor signature fitting, but no consistent aggregate advantage is established; classical spectral methods are faster in this implementation. |
| E03 | Heterogeneous functional families, signature fitting, coefficient fitting, Taylor, and Padé | Richer families help selected interpolation cases, while coefficient-space fitting has modest aggregate gains. No general advantage over Padé or stable high-order extrapolation is established. |
| E03-B | Use D0-D5 descriptors to classify function families and select shared bases | D3 reaches 0.76 held-out family accuracy, but signature-based neighbor choice does not consistently improve held-out basis transfer over conventional descriptors or independent selection. Identical signatures can describe functionally different exponentials. |
| E04 | Joint versus independent shared-atom reconstruction under matched error, storage, and work controls | B2 has a lower marginal median error; in the corrected Q50 serialized-byte paired audit it wins 206/540 comparisons against B1. It does not win every budget; no blanket joint-sharing superiority is supported. |
| E05 | Reconstruct a frozen 4-24-3 GELU layer using six value-only methods | M4 beats weight pruning in several matched settings and is especially effective on clustered teachers, but does not dominate activation-aware pruning and deduplicated independent selection under all constraints. Dense CPU timing does not show proportional speedup. |

E01-E03-B results and scope limits are summarized in the
[consolidated results](05_results_and_limitations.md). Full experimental
details and raw outputs are in each linked report:
[E01](../experiments/synthetic/e01_report.md),
[E02](../experiments/synthetic/e02_report.md),
[E03](../experiments/synthetic/e03_report.md),
[E03-B](../experiments/synthetic/e03b_report.md),
[E04](../experiments/synthetic/e04_report.md), and
[E05](../experiments/mlp/e05_report.md).

## Hypotheses and overall answer

- **Can a finite differential signature identify a function?** No. It is
  invariant to transformations that change function values and does not
  uniquely identify arbitrary functions.
- **Does stronger family classification imply good basis transfer?** No. E03-B
  supplies a counterexample: its best classifier did not yield superior
  held-out basis transfer.
- **Does joint functional selection help?** Sometimes. E04's corrected
  paired results favor B2 at the Q50 serialized-byte budget, while other
  budgets and selected regimes differ. E05's M4 beats M1 in 39/45 paired
  in-distribution cases at a 12-neuron cap but wins only 31/45 against M5.
- **Does compact structure guarantee faster inference?** No. E05's sparse
  operation estimates are not sparse-kernel timings. M2's duplicated units
  are slower than M3's deduplicated model in the measured dense-PyTorch
  implementation.
- **Does activation effective rank predict compression difficulty?** The
  pooled E05 association is confounded by teacher regime; within-regime
  correlations are inconsistent.

Accordingly, differential signatures are **not established as a practically
useful general structural similarity measure for choosing shared functional
bases beyond conventional representations**. Controlled joint selection can
help particular dictionaries, teachers, and budgets, but those gains do not
validate signatures as the selector and do not establish general neural
compression benefits.

## Methodological corrections and limitations

- E03's D0 calibration values were moved off the held-out evaluation grid;
  the initial overlapping result was discarded.
- E03-B reports descriptor coverage/failure separately and preserves
  outliers rather than replacing invalid signatures with finite values.
- E04's earlier report overstated several paired win counts. The independent
  audit of the existing matched-budget CSV gives B2 206 wins, 334 losses, and
  zero ties against B1 at Q50 serialized bytes; the marginal medians remain
  B2 0.002448 and B1 0.003748. Lower marginals do not imply a paired majority.
  The E04 sweep was not rerun and its numerical result tables were not altered.
- E05 is a small synthetic 4-24-3 MLP demonstration with five seeds per
  teacher regime. T3 is trained on a fixed analytic task, not a pretrained
  model. Validation selects among fixed candidate configurations; all
  reported test values remain held out. The OOD distribution and CPU timing
  are limited controls.

The experiments use fixed model classes, finite grids, small synthetic
datasets, selected algorithmic baselines, and short CPU runs. They do not
test real Transformers, language-model perplexity, GPU kernels, or broad
generalization guarantees.

## Implemented work versus established mathematics

The repository contains runnable experiment code, analytic controls,
automated tests, data-generation protocols, transparent cost accounting,
reports, and machine-readable outputs. These are engineering and
reproducibility contributions scoped to the experiments. The mathematical
tools used—Taylor expansions, derivative ratios, Prony/spectral recovery,
nonlinear least squares, Padé approximation, OMP/S-OMP, least squares,
singular-value/effective-rank diagnostics, and structured neuron pruning—are
established techniques. No new theorem, universal compression guarantee,
state-of-the-art method, or scientific novelty claim is made.

The final E05 code and reproducibility instructions are in
[e05_neural_reconstruction.py](../experiments/mlp/e05_neural_reconstruction.py)
and [reproducibility instructions](06_reproducibility.md). No commit or push is
included in this project closure.
