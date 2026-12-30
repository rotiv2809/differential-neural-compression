# E01 — Analytical Properties and Numerical Stability of Differential Signatures

**Scientific analysis | Status:** analytical predictions supported within the tested regime; no claim of reconstruction superiority.

**Provenance:** This AI-assisted analysis interprets the original E01 execution
report and repository outputs; it does not replace them. See the repository's
[provenance record](../../docs/provenance.md).

## 1. Research question

What information does a differential signature retain about the structure of an analytic function, and under which numerical conditions does that information become difficult to recover?

E01 establishes the mathematical and numerical baseline for the subsequent identification experiments. It is not a neural compression benchmark.

## 2. Mathematical formulation

Let $s_n=f^{(n)}(x_0)$ denote **raw derivatives**, not Taylor coefficients. Define, wherever the denominators are nonzero,

$$
R_n=\frac{s_{n+1}}{s_n},\qquad
M_n=\frac{s_ns_{n+2}}{s_{n+1}^2},\qquad
H_n=\begin{pmatrix}s_n&s_{n+1}\\s_{n+1}&s_{n+2}\end{pmatrix}.
$$

The determinant identity is

$$
M_n-1=\frac{\det H_n}{s_{n+1}^2}.
$$

The inverse recurrence is $R_{n+1}=M_nR_n$ and $s_{n+1}=R_ns_n$. Given $s_0,s_1$ and a nonsingular signature sequence, this recovers the corresponding derivatives. The resulting Taylor polynomial uses coefficients $s_n/n!$. Thus, in exact arithmetic on the nonsingular domain, signatures and the two anchors are a reparameterization of the finite jet, not additional information.

Under $g(x)=a f(bx+c)$, with nonzero $a,b$ and matched expansion points, the factor $ab^n$ cancels in $M_n$. Adding a constant to the output need not preserve $M_0$. These invariances motivate investigating whether signatures offer a useful numerical representation.

### 2.1 Structural reference cases

| Function (at $x_0=0$) | Signature, where defined |
|---|---|
| $Ae^{\lambda x}$ | $M_n=1$ |
| $(1-\lambda x)^{-1}$ | $M_n=1+1/(n+1)$ |
| $\log(1+\lambda x)$ | $M_n=1+1/n$, for $n\geq1$ |

For a mixture of two distinct positive exponentials,

$$
f(x)=Ae^{\lambda x}+Be^{\mu x},\qquad
s_n=A\lambda^n+B\mu^n,
$$

define $q=\mu/\lambda$ and $t_n=(B/A)q^n$. Direct expansion gives

$$
M_n-1=\frac{(1-q)^2t_n}{(1+qt_n)^2},
\qquad
\det H_n=AB(\lambda\mu)^n(\lambda-\mu)^2.
$$

For fixed positive amplitudes and $0<q<1$, the deviation from the exponential reference decays geometrically in derivative order as $n\to\infty$. At fixed order and $q\to1$, the separation signal vanishes quadratically. A descriptor that is increasingly close to one therefore need not identify a single exponential uniquely.

The Hankel matrix can also be expressed as a sum of two rank-one matrices. For $n=0$, with $u=(1,\lambda)^T$ and $v=(1,\mu)^T$,

$$
H_0=Auu^T+Bvv^T.
$$

As the two directions become parallel, the smallest eigenvalue approaches zero. For $A=B=\lambda=1$ and $q\to1$, $\kappa_2(H_0)\sim16/(1-q)^2$. This describes sensitivity of the corresponding inverse problem, not an equality between condition number and observed reconstruction error.

### 2.2 Perturbation prediction

For small multiplicative perturbations $\widetilde s_n=s_n(1+\varepsilon_n)$ and nonzero $M_n$,

$$
\frac{\widetilde M_n-M_n}{M_n}
=\varepsilon_n+\varepsilon_{n+2}-2\varepsilon_{n+1}
+O(\|\varepsilon\|^2).
$$

This predicts a local first-order error and a second-order remainder when the relative perturbations are small. It does not imply a universal exponential amplification law. Under additive noise, relative perturbations can become large near zero derivatives, even if the absolute noise scale is small.

## 3. Experimental protocol

The technical report documents a CPU-only PyTorch float64 sweep:

- $A=\lambda=1$; $q\in\{0.1,0.3,0.5,0.7,0.9,0.99,0.999\}$ and $B/A\in\{0.1,1,10\}$.
- Raw derivatives of orders 0–32, giving signatures of orders 0–30.
- Noise scales $\sigma\in\{0,10^{-8},10^{-6},10^{-4},10^{-2}\}$, with five deterministic seeds.
- Multiplicative relative noise and additive Gaussian noise normalized by the observed sequence's clean $s_0$, then rescaled. The same seed's Gaussian vector is used for both noise constructions.
- Taylor orders 2, 4, …, 32, evaluated at $x\in\{0.1,0.25,0.5\}$.
- Exact and near-zero denominators are reported separately; the diagnostic threshold is $10^{-12}\max_i|s_i|$. No epsilon replacement is used. This is a fixed heuristic diagnostic, not a universal definition of singularity.

The sweep contains **1,050 configurations and 32,550 order-level records**. Separate analytical controls cover rational and logarithmic functions, cancellation, trigonometric zeros and non-finite derivatives. The quantitative noise sweep itself covers positive exponential mixtures only.

## 4. Results

### 4.1 Analytical agreement and separation

All 32,550 positive-mixture signatures were classified as defined. The maximum absolute clean-signature error and maximum determinant-identity residual in the sweep were both $4.44\times10^{-16}$.

| Mode ratio $q$ | Mean $\lvert M_n-1\rvert$ (3 amplitude ratios, 31 orders) | Range of $\kappa_2(H_0)$ |
|---:|---:|---:|
| 0.1 | $3.90\times10^{-2}$ | 9.08–52.48 |
| 0.9 | $1.33\times10^{-3}$ | $1.45\times10^3$–$4.75\times10^3$ |
| 0.99 | $1.40\times10^{-5}$ | Not quoted in the supplied report |
| 0.999 | $1.39\times10^{-7}$ | $1.60\times10^7$–$4.84\times10^7$ |

The shrinking signal and increasing condition numbers support the predicted loss of identifiability as the modes approach one another.

### 4.2 Noise and reconstruction

| Metric | Multiplicative relative noise | Additive noise normalized by $s_0$ |
|---|---:|---:|
| Mean absolute $M_n$ error, $\sigma=10^{-2}$ | $1.92\times10^{-2}$ | $6.25\times10^{-2}$ |
| Mean first-order remainder, $\sigma=10^{-4}$ | $3.18\times10^{-8}$ | $7.05\times10^{-7}$ |
| Mean first-order remainder, $\sigma=10^{-2}$ | $3.19\times10^{-4}$ | $7.54\times10^{-3}$ |
| Mean maximum functional absolute error, order 32, $\sigma=10^{-2}$ | $4.67\times10^{-2}$ | $4.85\times10^{-2}$ |

Increasing $\sigma$ from $10^{-4}$ to $10^{-2}$ increased the first-order remainder by approximately $10^4$ in both models, consistent with a quadratic remainder in this regime. The additive and multiplicative noise models are not equal relative-error budgets at every derivative order.

Direct noisy Taylor evaluation and Taylor reconstruction through signatures agreed to floating-point precision when the recurrence was defined. **This is an expected round-trip consistency result, not evidence that signature fitting reconstructs functions better than direct derivatives.** E01 did not independently approximate or perturb the signatures after extraction.

### 4.3 Singular cases and automated validation

The cancellation control $s_n=1-4(0.5)^n$ gives $s_2=0$, rendering $M_1$ undefined. Trigonometric controls distinguish defined zero numerators from undefined denominators. Non-finite inputs are classified without numerical repair. A defined zero signature is not sufficient to guarantee that the entire inverse recurrence can subsequently continue through derivative zeros.

The supplied execution report records 27 focused tests passed, 41 total tests passed, and a 9.32-second experiment runtime. These are reported execution results, not independently rerun for this scientific analysis.

## 5. Interpretation and verdict

| Prediction | Verdict in E01 |
|---|---|
| Analytical signature and Hankel identities | Supported |
| Loss of separation signal near coincident positive modes | Supported |
| Increasing Hankel ill-conditioning near coincident modes | Supported |
| First-order perturbation model | Supported at sufficiently small tested noise |
| Exact nonsingular signature-to-jet reconstruction | Supported to floating-point precision |
| Superior functional approximation using signatures | Not tested by the round-trip control |

**Scientific verdict:** E01 validates the implementation against analytical expectations in the specified regime and confirms that a small absolute signature error can obscure an even smaller structural signal. It establishes a useful descriptive representation and a clear inverse-problem limitation, not an additional source of information or a compression advantage.

## 6. Limitations and next question

The numerical sweep uses a finite grid, Gaussian perturbations, five seeds, and positive real exponential mixtures. Zero-noise repetitions do not add independent statistical evidence. Results do not cover general derivative-error covariance, signed mixtures under noise, arbitrarily high orders, or arbitrary analytic functions. Finite Taylor accuracy at the tested points is local evidence only.

E02 therefore asks whether identifying the same exponential mixture through its normalized signature offers a measurable advantage over direct spectral identification, including minimal Prony, overdetermined Prony, and Matrix Pencil, under common observations and separately measured parameter and function accuracy.

## 7. Evidence and reproduction

- Source: the [E01 technical report](e01_report.md) and [experiment metadata](../../results/e01_metadata.json), supplemented by the E01 figures. The derivations above are analytical; numerical values are transcribed from the report, not estimated from the plots.
- Repository artifacts: [experiment runner](e01_analytical_signatures.py), [analytical tests](../../tests/test_e01_analytical_signatures.py), [order-level results](../../results/tables/e01_results.csv), and generated figures for [signature error](../../results/figures/e01_signature_error.png), [mode separation](../../results/figures/e01_mode_separation.png), [Hankel conditioning](../../results/figures/e01_hankel_conditioning.png), [noise linearization](../../results/figures/e01_noise_linearization.png), and [functional reconstruction](../../results/figures/e01_function_reconstruction.png).
- Portable commands (from the repository root in the configured Python environment):

```bash
python -m pytest -q tests/test_e01_analytical_signatures.py
python -m pytest -q
python -m experiments.synthetic.e01_analytical_signatures
```

The [original technical report](e01_report.md) remains the execution record.
This document is a scientific interpretation of the supplied evidence; no
original report, data, metadata, or figure is replaced.
