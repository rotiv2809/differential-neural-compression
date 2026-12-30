# E04 mathematical formulation: joint functional reconstruction

## 1. Vector-valued functions and shared atoms

Let

$$
F(x)=[f_1(x),\ldots,f_p(x)]^T
$$

and let $\mathcal{D}=\{\psi_1,\ldots,\psi_D\}$ be one fixed admissible
dictionary of scalar functions. A dictionary representation chooses a support
$S_i\subseteq\{1,\ldots,D\}$ and coefficients $c_{ij}$ for each output:

$$
f_i(x)\approx\sum_{j\in S_i}c_{ij}\psi_j(x).
$$

Its joint atom pool is $S=\bigcup_iS_i$, so

$$
\widehat F(x)=C\Psi_S(x),\qquad
\Psi_S(x)=[\psi_j(x)]_{j\in S},\qquad C\in\mathbb R^{p\times |S|}.
$$

The atom count is $|S|$, while the number of active output coefficients is
$\sum_i|S_i|$. They are different quantities. A shared atom may be evaluated
once and reused for several outputs, but each nonzero coefficient still
requires storage and a multiply-add.

For a fixed per-output tolerance $\epsilon$, let $k_i(\epsilon)$ be the
optimal minimum support size for output $i$ and let
$K_{\rm shared}(\epsilon)$ be the optimal minimum size of the union pool that
meets every output constraint under the same fixed dictionary and error
definition,

$$
\max_i k_i(\epsilon)\leq K_{\rm shared}(\epsilon)
\leq\sum_i k_i(\epsilon).
$$

These are bounds on optimal cardinalities. OMP and simultaneous OMP are
greedy algorithms and do not certify or generally realize these minima.

The lower bound follows because a pool with fewer than $k_i$ atoms cannot
represent output $i$. The upper bound follows by taking the union of
independently admissible supports. The lower bound need not be attained:
different outputs can require different supports, even when their individual
support sizes are equal. The bounds concern support minima, not optimizer
outputs; the greedy estimates in E04 are empirical and are not certificates
of global minimality.

For example, each of $e^x,e^{2x},e^{3x}$ uses one exponential atom
individually. These functions are linearly independent on every interval with
nonempty interior, so one shared atom multiplied by constant output
coefficients cannot represent all three exactly. In this example
$\max_i k_i=1$ but $K_{\rm shared}=3$.

## 2. Six quantities that must remain distinct

1. **Distinct functional atoms:** unique scalar functions evaluated at an
   input point.
2. **Nonzero output coefficients:** active links from outputs to atoms.
3. **Stored real parameters:** fitted coefficients, learned atom parameters,
   or low-rank factors.
4. **Support/index storage:** references to a fixed external dictionary or to
   a shared atom pool.
5. **Functional rank:** the dimension of the output-function span, estimated
   from the singular spectrum of a calibration-sampled function matrix.
6. **Approximation error:** the discrepancy on calibration, validation, or
   held-out inputs, each reported separately.

These are not interchangeable. In particular, a rank-one collection may
still need two atoms in a restricted dictionary: if the common output shape
is $e^{0.7x}+e^{-0.4x}$ and the admissible dictionary contains those two
exponentials but not their sum as a primitive atom, all outputs can be
scalar multiples of one function (functional rank one) while the restricted
dictionary requires two distinct atoms. Conversely, an atom pool can be much
larger than functional rank when supports are redundant or nearly dependent.

## 3. Sampled functional rank

For calibration inputs $x_1,\ldots,x_n$, define

$$
Y_{\rm cal}[m,i]=f_i(x_m),\qquad
Y_{\rm cal}\in\mathbb R^{n\times p}.
$$

If $Y_{\rm cal}=U\Sigma V^T$, the numerical rank uses a fixed relative
singular-value threshold. Effective rank is

$$
r_{\rm eff}=\exp\left(-\sum_j q_j\log q_j\right),\qquad
q_j=\frac{\sigma_j^2}{\sum_l\sigma_l^2},
$$

with zero-energy terms omitted. Energy ranks count singular values required
to retain 90%, 95%, or 99% of squared singular-value energy. These are
calibration-based diagnostics, not test-set model selectors. Near-coincident
exponential rates can yield exact rank $p$ but a rapidly decaying spectrum,
so rank and approximate compressibility can disagree.

## 4. Reconstruction estimators

Let $A_{\rm cal}[m,j]=\psi_j(x_m)$ and let $Y_{\rm cal}$ be the observed
calibration matrix. Independent OMP solves one sparse regression per output.
Deduplication (B1) forms the union of those fitted supports and changes no
coefficient or prediction.

S-OMP (B2) normalizes each output by its calibration RMS, normalizes candidate
columns by their calibration Euclidean norm, and greedily chooses the atom
with largest sum of squared residual correlations across normalized outputs.
After each selection it refits all output coefficients by least squares.
Output normalization prevents large-amplitude outputs from dominating atom
selection; recovered coefficients are rescaled to the original output units.

B3 chooses a short common S-OMP prefix, then greedily adds output-specific
atoms to each residual and refits the final per-output support. It is an
explicit, bounded heuristic, not a global joint optimizer.

B4 fits a degree-12 Chebyshev expansion from calibration observations, takes
an SVD of that calibration-fitted coefficient matrix, and truncates its rank.
For coefficient matrix $A=U\Sigma V^T$, the rank-$r$ prediction is

$$
\widehat F_r(x)=T(x)U_r\Sigma_rV_r^T,
$$

where $T(x)$ is the Chebyshev row evaluated at $2x$. The SVD uses calibration
data only. Held-out target values are used only to score the resulting
models.

B5 fits the known generating supports and is an oracle positive control. Its
ground-truth atoms and support are never passed to B0-B4 and it is not ranked
as a deployable method.

## 5. Representation and evaluation accounting

For dictionary models, the report separately records the union atom count,
active coefficient count, dense and sparse coefficient counts, dictionary
index bytes, and per-model serialized bytes. The fixed candidate dictionary
is accounted once separately from per-model storage. A stored float64 is 8
bytes and a stored dictionary/pool index is 4 bytes; headers and support
mapping follow the explicit format in the E04 protocol. Continuous atom
parameters are stored only for off-grid oracle atoms.

Estimated evaluation work reports nonlinear function evaluations separately
from coefficient multiply-adds. It is a computational proxy, not a promised
wall-clock speedup. Measured fitting and evaluation time are reported
separately. For B4 the stored factorization and Chebyshev evaluation work are
counted from its fitted coefficient factors and polynomial degree.

Global relative $L_2$ error is

$$
\frac{\|\widehat Y-Y\|_F}{\|Y\|_F}.
$$

Per-output error is $\|\widehat y_i-y_i\|_2/\|y_i\|_2$. Outputs whose
reference norm is no larger than $10^{-12}$ times the largest output norm
have undefined per-output relative error and are counted explicitly; they
are not assigned a finite fallback. Interpolation and valid-domain
extrapolation use disjoint held-out grids.

