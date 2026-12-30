# E04: Joint functional reconstruction and shared bases

## Verdict

E04 shows that a shared functional dictionary can lower reconstruction error
in some tested settings, but it does **not** establish a consistent practical
advantage over deduplicated independent reconstructions at matched storage and
estimated evaluation-work budgets. Simultaneous OMP (B2) had the lowest
overall selected-model median held-out error, but its selected models used
more storage and more active coefficients on average. Its matched-budget
advantage over B1 depended on the budget level. Partial sharing (B3) was also
not uniformly better than the independent or deduplicated controls.

This experiment tests functional reconstruction and atom sharing. It does
not use differential signatures and therefore is not evidence that
signatures are useful for choosing shared bases.

## Mathematical formulation

For outputs $f_1,\ldots,f_p$ represented by a fixed dictionary
$\mathcal D=\{\psi_j\}$, let $k_i(\epsilon)$ be the optimal minimum number of atoms
needed for output $i$ at a common error tolerance, and let
$K_{\rm shared}(\epsilon)$ be the minimum union-pool size meeting every
output's tolerance. A shared pool must contain enough atoms for the hardest
individual output, while taking the union of individual supports is always
feasible:

$$
\max_i k_i(\epsilon)\le K_{\rm shared}(\epsilon)
\le \sum_i k_i(\epsilon).
$$

The bounds are about true minima, not the greedy supports returned by this
runner. Three functions can each require one atom independently and still
need three shared atoms: $e^x,e^{2x},e^{3x}$ are linearly independent on
every interval with nonempty interior. Conversely, outputs may be scalar
multiples of a single function while that shape itself requires multiple
atoms in a restricted dictionary. Thus functional rank, distinct atom
count, coefficient count, storage, and approximation error are separate
quantities. The full derivation and cost conventions are in the
[mathematical formulation](./e04_mathematical_formulation.md).

## Experimental protocol

The [frozen protocol](./e04_protocol.md) defines four support regimes:
complete sharing (A1), partial sharing (A2), no sharing (A3), and nearby
exponential rates (A4). It uses $p\in\{4,8,16\}$ outputs, five generation
seeds, in-dictionary and off-grid conditions, and three calibration-noise
levels ($0,10^{-4},10^{-2}$ times each output's calibration RMS). A4 also
uses three center-rate spacings. This yields 180 generated collections and
540 collection/noise cases. Each output is generated from three atoms with
signed coefficients; all targets are finite on the calibration,
validation, interpolation, and extrapolation grids.

The fixed candidate dictionary has 129 atoms. Calibration uses 25 points,
validation uses 12 disjoint points, and held-out scoring uses 96 interpolation
and 40 extrapolation points. B0 is independent OMP; B1 deduplicates B0's
selected supports without changing predictions; B2 is output-normalized
simultaneous OMP; B3 uses a small common prefix plus local OMP atoms; B4 is a
calibration-fitted degree-12 Chebyshev/SVD model; B5 refits known generating
supports as a noncompetitive oracle. Validation selection uses a fixed
worst-output relative-error target of 0.05. Matched-budget choices are
selected using validation only, with the held-out test used only for scoring.

## Results

The full CPU/float64 run completed in **37.1 seconds**. It wrote 25,225
candidate model rows, 3,240 selected-model rows (including oracle records),
1,620 rank records, 16,200 matched-budget records, and 25,200 support rows.
All 3,240 selected-model records have `status=ok`; all have zero undefined
relative-error outputs on validation and test. At the Q25 matched budget,
B4 had no candidate under the budget in 180 cases for each budget type; these
are recorded as `no_option_under_budget`, not as fit failures.

### Selected models

Across all 540 cases, median held-out global relative $L_2$ error was:

| Method | Median error | Mean error | Median sparse bytes | Median work units | Median distinct atoms |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 independent OMP | 0.00482 | 0.00650 | 152 | 36 | 9 |
| B1 deduplicated B0 | 0.00482 | 0.00650 | 196 | 34 | 9 |
| B2 simultaneous OMP | **0.00242** | **0.00329** | 308 | 51 | 3 |
| B3 partial sharing | 0.00342 | 0.00435 | 256 | 45 | 5 |
| B4 Chebyshev/SVD | 0.04922 | 0.86255 | 280 | 64 | 2 |

B1 reproduces the selected B0 support and predictions exactly; its compact
encoding has extra pool-index overhead in this byte convention, so
deduplication reduces the estimated nonlinear evaluations (median work 34
versus 36) but not the reported median serialized size (196 versus 152
bytes). B2 uses a smaller atom pool yet more coefficients (median 24 versus
12 for B0), which makes its median sparse representation larger. B4's high
mean and median error reflect a long tail of large finite held-out errors;
validation selection does not guarantee extrapolation accuracy.

On clean-calibration cases alone, B2's median held-out error was 0.00119
(interpolation 0.00033; extrapolation 0.00203). B0/B1 were 0.00250
interpolation and 0.00609 extrapolation at the median. The known-support B5
oracle had median test error $5.1\times10^{-16}$ with clean calibration,
$5.0\times10^{-5}$ at noise $10^{-4}$, and $4.94\times10^{-3}$ at noise
$10^{-2}$. The oracle establishes an attainable in-family control, not a
deployable method.

### Results by sharing regime and dictionary condition

The following selected-model medians aggregate the three noise levels, five
seeds, and all output counts; A4 additionally aggregates its three spacings.
Each regime/condition cell contains 225 cases, except A4's 675.

| Sharing regime | Dictionary | B0 | B1 | B2 | B3 | B4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A1 complete | In-dictionary | 0.01038 | 0.01038 | 0.00312 | 0.00411 | 0.02389 |
| A1 complete | Off-grid | 0.00648 | 0.00648 | 0.00391 | 0.00391 | 0.02955 |
| A2 partial | In-dictionary | 0.00727 | 0.00727 | 0.00209 | 0.00363 | 0.05722 |
| A2 partial | Off-grid | 0.00986 | 0.00986 | 0.00458 | 0.00408 | 0.04997 |
| A3 none | In-dictionary | 0.00777 | 0.00777 | 0.00251 | 0.00304 | 0.05472 |
| A3 none | Off-grid | 0.00755 | 0.00755 | 0.00425 | 0.00150 | 0.06049 |
| A4 similar | In-dictionary | 0.00219 | 0.00219 | 0.00121 | 0.00224 | 0.05074 |
| A4 similar | Off-grid | 0.00392 | 0.00392 | 0.00122 | 0.00392 | 0.05565 |

These are descriptive medians, not paired comparisons at a common retained
cost. B2 has a lower selected-model median than B0/B1 in each of these
strata, while B3 varies by regime and grid condition.

### Matched storage and estimated work

Each Q-level is a pooled empirical budget. Methods choose among their
validation-scored options under that common cap; it is not a guarantee of
identical actual costs in every individual case. Median test error by budget
was:

| Budget | Q-level | B0 | B1 | B2 | B3 | B4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Serialized bytes | Q25 | 0.00494 | 0.00583 | 0.01049 | 0.00688 | 0.21278* |
| Serialized bytes | Q50 | 0.00238 | 0.00375 | 0.00245 | 0.00316 | 0.09514 |
| Serialized bytes | Q75 | 0.00018 | 0.00021 | 0.00022 | 0.00029 | 0.05469 |
| Estimated work | Q25 | 0.00588 | 0.00497 | 0.01049 | 0.00615 | 0.26096* |
| Estimated work | Q50 | 0.00375 | 0.00311 | 0.00192 | 0.00291 | 0.23221 |
| Estimated work | Q75 | 0.00025 | 0.00017 | 0.00020 | 0.00029 | 0.08858 |

`*` B4 has no Q25 option for 180 cases; its medians use the available 360
cases, unlike the 540-case medians for the other methods.

An independent row-level audit of `results/e04_matched_budgets.csv`
recomputes each comparison by `case_id`, `noise_sigma`, `budget_type`, and
`budget_level`. Method rows are unique. Invalid and `no_option` rows are
excluded from wins/losses and reported separately. Ties use
`math.isclose(rel_tol=1e-12, abs_tol=1e-15)`.

The corrected paired outcomes across all common budgets are:

| Budget | Level | B2 vs B0 W/T/L | B2 vs B1 W/T/L | B3 vs B0 W/T/L | B3 vs B1 W/T/L |
| --- | --- | ---: | ---: | ---: | ---: |
| Serialized bytes | Q25 | 84/0/456 | 227/0/313 | 61/127/352 | 131/292/117 |
| Serialized bytes | Q50 | 152/0/388 | 206/0/334 | 130/73/337 | 137/210/193 |
| Serialized bytes | Q75 | 168/0/372 | 187/0/353 | 126/71/343 | 144/325/71 |
| Estimated work | Q25 | 234/0/306 | 96/0/444 | 299/138/103 | 78/282/180 |
| Estimated work | Q50 | 259/0/281 | 227/0/313 | 183/130/227 | 146/119/275 |
| Estimated work | Q75 | 309/0/231 | 223/0/317 | 170/299/71 | 126/343/71 |

For each paired outcome, lower held-out error is a win. There are no ties for
B2 versus B0/B1 in this audit. At Q50 serialized bytes, the original marginal
medians remain approximately B0 0.00237566, B1 0.00374765, and B2 0.00244806.
A lower marginal median does not imply that a method wins a majority of
paired cases: B2's median is lower, but it wins only 206/540 comparisons
against B1.

At Q50 serialized bytes, the paired outcomes against both baselines by
regime and dictionary condition are:

| Sharing regime | Dictionary | N | B2 vs B0 W/T/L | B2 vs B1 W/T/L | B3 vs B0 W/T/L | B3 vs B1 W/T/L |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A1 complete | In-dictionary | 45 | 24/0/21 | 27/0/18 | 20/4/21 | 22/12/11 |
| A1 complete | Off-grid | 45 | 23/0/22 | 33/0/12 | 23/4/18 | 33/10/2 |
| A2 partial | In-dictionary | 45 | 22/0/23 | 30/0/15 | 5/0/40 | 10/2/33 |
| A2 partial | Off-grid | 45 | 21/0/24 | 30/0/15 | 15/1/29 | 27/4/14 |
| A3 none | In-dictionary | 45 | 18/0/27 | 31/0/14 | 8/0/37 | 18/0/27 |
| A3 none | Off-grid | 45 | 23/0/22 | 27/0/18 | 0/1/44 | 5/3/37 |
| A4 similar | In-dictionary | 135 | 11/0/124 | 16/0/119 | 31/26/78 | 15/84/36 |
| A4 similar | Off-grid | 135 | 10/0/125 | 12/0/123 | 28/37/70 | 7/95/33 |

Aggregated across the 270 A1-A3 cases, B2 wins 178 comparisons against B1;
the 270 A4 cases contribute 28 wins, totaling 206/540. B2 does not dominate
all sharing regimes or dictionary conditions. B3 remains regime- and
budget-dependent. The matched-work table shows mixed wins and losses rather
than a uniform joint-selection advantage.

The earlier overstatement was a documentation/aggregation defect, not a change
to the original CSV or a rerun: no existing correction script or generated
paired table reproduced the former overstatement.
This audit establishes useful matched-budget evidence in parts of this
controlled setting, but it does not support a blanket claim that joint
selection dominates at all constraints.

### Rank, validity, and figures

At the fixed relative singular-value threshold, the generating-atom matrix
had full column rank in 40 of the 180 distinct collections: all 30 A1 cases,
10 of 30 A2 cases, and none of the A3 or A4 cases. Rank deficiency here is a
calibration-grid/atom-matrix diagnostic, not proof of functional identity.
The low-spacing A4 targets remain highly approximable despite exact
differences between rates. B5 and selected-model errors are retained in the
CSV, including finite outliers.

The ten generated figures are:

1. [Representative targets](../../results/figures/e04_representative_targets.png)
2. [Support heatmaps](../../results/figures/e04_support_heatmaps.png)
3. [Singular-value spectra](../../results/figures/e04_singular_value_spectra.png)
4. [Error versus distinct atoms](../../results/figures/e04_error_vs_distinct_atoms.png)
5. [Error versus serialized size](../../results/figures/e04_error_vs_serialized_size.png)
6. [Error versus evaluation cost](../../results/figures/e04_error_vs_evaluation_cost.png)
7. [Pareto frontiers](../../results/figures/e04_pareto_frontiers.png)
8. [Joint versus independent complexity](../../results/figures/e04_joint_vs_independent_complexity.png)
9. [Error versus functional rank](../../results/figures/e04_error_vs_functional_rank.png)
10. [In-dictionary versus off-grid](../../results/figures/e04_in_vs_off_grid.png)

Raw outputs are [model results](../../results/e04_model_results.csv),
[selected models](../../results/e04_selected_models.csv),
[matched budgets](../../results/e04_matched_budgets.csv),
[rank results](../../results/e04_rank_results.csv),
[supports](../../results/e04_supports.csv),
[summary JSON](../../results/e04_results.json), and
[run metadata](../../results/e04_metadata.json).
The independent row-level recomputation is implemented by
[e04_paired_audit.py](e04_paired_audit.py) and its focused regression test is
`tests/test_e04_paired_audit.py`.

## Limitations and interpretation

- OMP, S-OMP, and B3 are greedy heuristics; the results do not certify
  globally minimal supports or attain the mathematical lower bound.
- The dictionary, analytic families, input domain, and budgets are fixed and
  synthetic. No neural-network layer, learned dictionary, GPU, or signature
  descriptor was evaluated.
- The estimated operation count is a transparent proxy, not a wall-clock
  speedup. Serialized bytes use the explicit format in the protocol.
- Validation-based selection can have high extrapolation error, particularly
  for the polynomial factorization. The held-out results should not be read
  as a universal ranking of Chebyshev models or sparse dictionaries.
- In-dictionary exact-support controls and off-grid approximation controls
  answer different questions; their outcomes are not pooled as if they were
  the same task.

The measured conclusion is therefore narrow: joint selection can improve
some regimes and budgets, but the evidence does not show a consistent
advantage over independent/deduplicated fitting at matched representation
and work budgets. It neither validates nor falsifies differential
signatures as descriptors; that requires the separate E03-B comparison.
