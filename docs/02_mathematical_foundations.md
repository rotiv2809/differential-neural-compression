# Mathematical foundations

This document describes the established mathematics used in E01-E05 and
distinguishes it from the repository's controlled experimental claims.
Definitions below are local; a finite derivative jet does not determine an
arbitrary function outside assumptions on analyticity and a convergence domain.

## 1. Scalar derivatives and signatures

For a sufficiently differentiable scalar function at a point x0, write the unscaled derivatives

$$s_n = f^{(n)}(x_0),\qquad R_n = s_{n+1}/s_n.$$

When the participating denominators are nonzero,

$$M_n = \frac{s_n s_{n+2}}{s_{n+1}^2}=\frac{R_{n+1}}{R_n},\qquad J_n=\log M_n.$$

The corresponding recurrence is

$$R_{n+1}=M_nR_n,\qquad s_{n+1}=R_ns_n.$$

A real log requires positive M_n; a complex log requires a branch convention and nonzero M_n. Exact zeros or very small denominators must be handled explicitly. These quantities are not invariants of arbitrary transformations of the function; specify which transformations preserve them. A finite list of derivatives does not determine an arbitrary global function.

An adjacent-ratio representation is therefore nonlinear and denominator
sensitive. The structural signature has additional cancellation:

$$
M_n=\frac{s_ns_{n+2}}{s_{n+1}^2}
=\frac{s_n/s_{n+1}}{s_{n+1}/s_{n+2}}.
$$

The ratio is only meaningful when $s_{n+1}$ and $s_{n+1}/s_n$ are stable.
The experiments mark singular or unavailable descriptors rather than silently
replacing undefined values with finite constants.

### Invariance and non-identifiability

Suppose a derivative sequence is transformed by
$s_n\mapsto A\lambda^n s_n$. Then

$$
\frac{(A\lambda^ns_n)(A\lambda^{n+2}s_{n+2})}
     {(A\lambda^{n+1}s_{n+1})^2}
=M_n,
$$
provided the denominator is nonzero. This models amplitude and input-scale
information up to the domain assumptions of the transformation. It does not
identify the original function: $Ae^{\lambda x}$ and $Be^{\mu x}$ can share
numerically similar signatures while having different rates and functional
behavior.

Scale-canonical Taylor coefficients remove two anchor degrees of freedom with

$$
\widehat c_n=\frac{c_n}{s_0R_0^n}.
$$

This control is linear in Taylor coefficients after computing $s_0$ and
$R_0$, rather than forming adjacent nonlinear derivative ratios. E03-B
compares this convention against raw structural signatures.

Historical family hypothesis: fit sequences with sums of terms such as theta * rho^n / n^alpha (for n >= 1). Discuss identifiability, convergence and whether a shared or independent dictionary is justified. These are models, not proven universal representations.

## 2. Interaction under addition

For the unnormalized Hankel determinant

$$H_n(f)=s_n s_{n+2}-s_{n+1}^2,$$

expanding H_n(f+g) gives H_n(f)+H_n(g) plus

$$s_n t_{n+2}+t_n s_{n+2}-2s_{n+1}t_{n+1},$$

where t_n denotes g's unscaled derivative. The cross term is a quadratic-form interaction, not nonlinearity of the underlying summation f+g. Ratios M_n contain additional nonlinear denominator effects. Derive and test any normalized interaction separately.

The square interaction term demonstrates why an additive function sum is not
generally represented by an independent sum of normalized scalar signatures.
Descriptor similarity is not an exact algebraic basis-sharing rule.

## 3. Exact GELU

Let Phi denote the standard normal CDF and phi its density. The exact activation is

$$g(z)=z\Phi(z),\quad g'(z)=\Phi(z)+z\phi(z).$$

$$g''(z)=(2-z^2)\phi(z),\qquad g'''(z)=(z^3-4z)\phi(z).$$

$$g^{(4)}(z)=(-z^4+7z^2-4)\phi(z).$$

The tanh approximation is a different analytic function; compute its derivatives separately and verify against autograd. Do not apply exact-GELU derivative formulas to the tanh variant.

## 4. Directional jets of an MLP

An isolated MLP with one hidden activation layer is

$$F(x)=b_o+\sum_i v_i\,g(w_i^T x+b_i).$$

For a direction u and m >= 1, the m-th directional derivative is exactly

$$D_u^m F(x)=\sum_i v_i\,g^{(m)}(w_i^T x+b_i)(w_i^T u)^m.$$

The zero-order term is F(x) itself, including its output bias. A local jet comprises orders 0 through k, with the input point and direction explicitly recorded. The Taylor coefficients along the direction are D_u^m F(x)/m!, not the unscaled derivatives. For mixed directions, specify their contraction and the symmetry convention.

For a multivariate input, first and higher derivative tensors belong to
symmetric tensor representations. Directional contractions avoid the need to
materialize an unnecessarily large full tensor and make linear feature
construction explicit.

## 5. Reconstruction as regularized least squares

For fixed surviving input weights, choose a matrix W of output weights. Each row of A_m contains the m-th directional derivative of the surviving hidden activations on one calibration sample/direction (A_0 contains activation values). Let B_m be the corresponding teacher output jet, with bias handled consistently.

$$\mathcal L(W)=\sum_{m=0}^k \mu_m\|A_mW-B_m\|_F^2+\lambda\|W-W_0\|_F^2.$$

For nonnegative order weights and lambda > 0, this linear-in-W problem has an SPD normal-equation matrix and unique minimizer; prefer numerically stable solves to explicitly forming an inverse. This convexity does **not** extend automatically to simultaneously learning activation parameters, input weights or the discrete mask.

$$G=\sum_m\mu_m A_m^T A_m+\lambda I,$$

$$C=\sum_m\mu_m A_m^T B_m+\lambda W_0,\qquad GW=C.$$

The 0-Jet case is the value-only proximal Ridge baseline. Match regularization, order normalization and data budgets when testing any higher order.

E05 instead freezes all hidden first-layer weights and biases and fits only
output coefficients from calibration activation values:

$$
\widehat V_S
=\arg\min_V\|G_SV-F(X_{\rm cal})+c\|_F^2,
$$

where $G_S$ is the activation matrix of the selected original hidden atoms.
This is established linear least-squares fitting, not nonlinear fine-tuning.

### Hankel, Prony, and spectral identification

For exponential sums
$f(x)=\sum_{j=1}^ka_je^{\lambda_jx}$, local derivatives satisfy a finite
recurrence and a Hankel moment matrix built from $s_n$ has rank at most $k$
in exact arithmetic. Spectral/Prony-style methods recover poles or exponent
rates from recurrence or Hankel eigenvalues. Classical Hankel rank does not
make the structural signature $M_n$ globally identifiable, and close modes
produce ill-conditioned generalized eigenvalue problems.

This connection explains E02's matching of spectral and derivative
identification baselines. It does not imply that signature fitting is a
general improvement over Prony, matrix-pencil, or Hankel methods.

## 6. Numerical conditioning and noise

Noisy derivatives amplify through

$$
\widetilde R_n=\frac{s_{n+1}+\epsilon_{n+1}}
                 {s_n+\epsilon_n},
\qquad
\widetilde M_n=
\frac{(\widetilde s_n)(\widetilde s_{n+2})}
     {\widetilde s_{n+1}^2}.
$$

The sensitivity grows with small denominators, adjacent derivative
cancellation, high derivative order, and close expansion nodes. E03-B used
relative and additive derivative perturbations and treated descriptor
coverage separately from classification accuracy. Undefined descriptors are
not converted to finite values.

Heterogeneous analytic families can have very different Taylor radii,
derivative magnitudes, offsets, and cancellation behavior. Matching a family
classifier's accuracy therefore does not establish matched reconstruction
error or basis transfer.

## 7. Kernels and tensor extensions

For any explicit feature map Phi(x), a Gram kernel K(x,y)=<Phi(x),Phi(y)> is PSD. Weighted concatenation of real jet features with nonnegative weights gives one such construction. This is a baseline mathematical construction, not a verification of every historical kernel definition. Audit the original signature interaction kernel separately; PSD, candidate selection and reconstruction are distinct questions.

High-dimensional full tensors become expensive. Directional contractions and symmetric representations avoid unnecessary dense materialization. Check equivalence on small dimensions before using scalable approximations.

## 8. Structural similarity versus basis sharing

An atom-dictionary reconstruction is a representation problem:

$$
f\approx\sum_{j\in S}\alpha_j\psi_j.
$$

Structural proximity may correlate with the same or similar family, but basis
sharing additionally depends on dictionary atoms, active coefficients,
target domain, fit procedure, coefficient budget, and storage/work accounting.
For $m$ targets with exact independent support sizes $k_i(\epsilon)$ and a
shared pool $S$,

$$
\max_i k_i(\epsilon)\le |S|\le\sum_i k_i(\epsilon).
$$

Here $k_i(\epsilon)$ means the optimal minimum atom count for target $i$
under the same fixed dictionary and approximation tolerance $\epsilon$. These
are cardinality bounds, not guarantees about a particular greedy solution.
Greedy procedures used in E03-B, E04, and E05 do not certify or realize these
optimal minima in general. A smaller descriptor distance is consequently only an
empirical prediction candidate, not a proof of a sparse shared representation.

## 9. E05 one-hidden-layer form

The frozen teacher in E05 is

$$
F(x)=V\,\operatorname{GELU}(Wx+b)+c,
$$

with 4 inputs, 24 exact-GELU atoms, and 3 outputs. Each hidden row
$w_j,b_j$ defines a functional atom
$\psi_j(x)=\operatorname{GELU}(w_j^Tx+b_j)$. M2/M3 keep output-specific
coefficients and deduplicate repeated atoms; M4 jointly selects a common
pool. The original teacher already shares activation evaluations across
outputs, so atom selection is a reconstruction-and-pruning experiment rather
than a new sharing mechanism.

## 10. Open questions and references

- What is genuinely new compared with established approximation, moment/Prony, derivative matching and pruning literature?
- What numerical stability and identifiability assumptions are necessary?
- How does jet preservation affect held-out functional error under equal cost?
- What portions of the historical kernel or signature theory remain valuable under matched budgets?

See [references](references.md). Add rigorous proofs and source attribution as each module is implemented.
