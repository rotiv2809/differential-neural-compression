# Mathematical foundations

This is a working notation and derivation guide. It distinguishes straightforward identities from hypotheses that require proof or experiment.

## 1. Scalar derivatives and signatures

For a sufficiently differentiable scalar function at a point x0, write the unscaled derivatives

$$s_n = f^{(n)}(x_0),\qquad R_n = s_{n+1}/s_n.$$

When the participating denominators are nonzero,

$$M_n = \frac{s_n s_{n+2}}{s_{n+1}^2}=\frac{R_{n+1}}{R_n},\qquad J_n=\log M_n.$$

The corresponding recurrence is

$$R_{n+1}=M_nR_n,\qquad s_{n+1}=R_ns_n.$$

A real log requires positive M_n; a complex log requires a branch convention and nonzero M_n. Exact zeros or very small denominators must be handled explicitly. These quantities are not invariants of arbitrary transformations of the function; specify which transformations preserve them. A finite list of derivatives does not determine an arbitrary global function.

Historical family hypothesis: fit sequences with sums of terms such as theta * rho^n / n^alpha (for n >= 1). Discuss identifiability, convergence and whether a shared or independent dictionary is justified. These are models, not proven universal representations.

## 2. Interaction under addition

For the unnormalized Hankel determinant

$$H_n(f)=s_n s_{n+2}-s_{n+1}^2,$$

expanding H_n(f+g) gives H_n(f)+H_n(g) plus

$$s_n t_{n+2}+t_n s_{n+2}-2s_{n+1}t_{n+1},$$

where t_n denotes g's unscaled derivative. The cross term is a quadratic-form interaction, not nonlinearity of the underlying summation f+g. Ratios M_n contain additional nonlinear denominator effects. Derive and test any normalized interaction separately.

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

## 5. Reconstruction as regularized least squares

For fixed surviving input weights, choose a matrix W of output weights. Each row of A_m contains the m-th directional derivative of the surviving hidden activations on one calibration sample/direction (A_0 contains activation values). Let B_m be the corresponding teacher output jet, with bias handled consistently.

$$\mathcal L(W)=\sum_{m=0}^k \mu_m\|A_mW-B_m\|_F^2+\lambda\|W-W_0\|_F^2.$$

For nonnegative order weights and lambda > 0, this linear-in-W problem has an SPD normal-equation matrix and unique minimizer; prefer numerically stable solves to explicitly forming an inverse. This convexity does **not** extend automatically to simultaneously learning activation parameters, input weights or the discrete mask.

$$G=\sum_m\mu_m A_m^T A_m+\lambda I,$$

$$C=\sum_m\mu_m A_m^T B_m+\lambda W_0,\qquad GW=C.$$

The 0-Jet case is the value-only proximal Ridge baseline. Match regularization, order normalization and data budgets when testing any higher order.

## 6. Kernels and tensor extensions

For any explicit feature map Phi(x), a Gram kernel K(x,y)=<Phi(x),Phi(y)> is PSD. Weighted concatenation of real jet features with nonnegative weights gives one such construction. This is a baseline mathematical construction, not a verification of every historical kernel definition. Audit the original signature interaction kernel separately; PSD, candidate selection and reconstruction are distinct questions.

High-dimensional full tensors become expensive. Directional contractions and symmetric representations avoid unnecessary dense materialization. Check equivalence on small dimensions before using scalable approximations.

## 7. Open questions and references

- What is genuinely new compared with established approximation, moment/Prony, derivative matching and pruning literature?
- What numerical stability and identifiability assumptions are necessary?
- How does jet preservation affect held-out functional error under equal cost?
- What portions of the historical kernel or signature theory remain valuable under matched budgets?

See [references](references.md). Add rigorous proofs and source attribution as each module is implemented.
