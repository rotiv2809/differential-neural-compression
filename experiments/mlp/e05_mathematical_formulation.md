# E05 mathematical formulation: shared hidden functional atoms

## 1. Teacher and reduced network

Let $x\in\mathbb R^4$, hidden width $h=24$, and output width $q=3$. The
frozen teacher is

$$
F(x)=V\,\phi(Wx+b)+c,
\qquad
\phi(z)=z\Phi(z),
$$

where $W\in\mathbb R^{h\times4}$, $b\in\mathbb R^h$,
$V\in\mathbb R^{3\times h}$, and $c\in\mathbb R^3$. The repository's exact
GELU implementation is used: $\phi(z)=z(1+\operatorname{erf}(z/\sqrt2))/2$.
Each hidden unit is the multivariate functional atom

$$
\psi_j(x)=\phi(w_j^Tx+b_j).
$$

For a selected neuron set $S$, define
$A_S(X)=[\psi_j(x_i)]_{i,j\in S}$ and center teacher outputs by the retained
teacher bias, $Y_0=F(X)-c$. Output recovery is the calibration least-squares
problem

$$
\widehat V_S^T=\arg\min_B\|A_S(X_{\rm cal})B-Y_0\|_F^2,
\qquad
\widehat F_S(x)=\widehat V_S\phi(W_Sx+b_S)+c.
$$

All methods retain the same teacher output bias. They fit no nonlinear
parameters and use no derivatives, signatures, regularization, or fine-tuning.

## 2. Selection methods

- M1 ranks original neurons by
  $\|w_j\|_2\|V_{:,j}\|_2$, keeps the top budget, then refits all output
  coefficients by least squares.
- M2 runs normalized-column OMP independently on each centered output,
  yielding output-specific support sets $S_1,S_2,S_3$.
- M3 replaces those supports with the unique pool
  $S=S_1\cup S_2\cup S_3$ and maps the same output coefficients into a
  shared output matrix. This is an exact re-encoding of M2.
- M4 applies simultaneous OMP to all centered outputs after normalizing each
  output by its calibration RMS. At each step it chooses the unused atom
  maximizing the sum of squared residual correlations, then refits all
  output coefficients by least squares.
- M5 ranks neurons by calibration activation RMS times outgoing-weight
  norm, then refits all output coefficients by least squares.

M0 is the unmodified teacher. It already evaluates each hidden neuron once
and shares the resulting activations across all outputs. Shared evaluation
is therefore present before compression; the experiment asks whether
selecting a smaller set improves the accuracy/cost trade-off against M1, M2,
M3, and M5.

## 3. Counts, representation, and arithmetic

The original teacher has
$4h+h+3h+3=195$ float64 parameters. A compact dense model with $u$ physical
hidden units has $(4+1+3)u+3=8u+3$ float64 parameters. M2 materializes
output-specific neuron copies, so its physical width is
$\sum_o|S_o|$; M3 stores one copy of each unique original neuron. Every
record distinguishes:

1. distinct original hidden neurons in the union of supports;
2. physical hidden-unit copies in the exported model;
3. active output coefficients;
4. dense and sparse float parameter counts;
5. support/index bytes for sparse output connectivity;
6. dense and sparse serialized byte counts;
7. nonlinear activation evaluations per input;
8. dense and sparse multiply-accumulate estimates per input.

All floating parameters are float64 (8 bytes), all sparse row/column indices
are int32 (4 bytes each), and a compact model header is 16 bytes. The
reported deployable serialized size is the smaller of the explicit dense
and COO-style sparse encodings. M0 uses the dense teacher encoding.

Sparse arithmetic is theoretical. All compact models, including those whose
reported sparse encoding is smaller, are timed with ordinary dense PyTorch
matrix multiplication. Thus the inference-time figure measures the exported
dense execution graph, not a sparse-kernel speedup.

## 4. Metrics and rank diagnostic

For predictions $\widehat Y$ and teacher values $Y$, global relative error is

$$
e_{\rm global}=\frac{\|\widehat Y-Y\|_F}{\|Y\|_F}.
$$

Per-output relative $L_2$ error uses the corresponding output-column norms;
the report includes its mean and maximum. The same metrics are computed for
validation, in-distribution interpolation-test, and higher-variance
out-of-distribution inputs.

For calibration activation matrix $A\in\mathbb R^{N\times24}$, let
$A=U\Sigma Q^T$. The effective rank is

$$
r_{\rm eff}=\exp\left(-\sum_j p_j\log p_j\right),\qquad
p_j=\frac{\sigma_j^2}{\sum_k\sigma_k^2}.
$$

This calibration-only diagnostic is compared with M4's held-out error at
12/24 selected neurons using Spearman rank correlation. Correlation is
descriptive across a small synthetic sample; it is not a rank-based model
selection rule or a general difficulty predictor.
