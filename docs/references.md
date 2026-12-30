# References

The following are established sources for techniques used in the study.
They do not establish the repository's experimental conclusions or novelty.
The repository does not claim to reproduce or compete with every named method.

| Domain | Topics to locate and compare | Question |
| --- | --- | --- |
| Optimization | Armijo/Wolfe, interpolation in line search, quasi-Newton methods | How does the exponential line-search model differ from prior methods? |
| Approximation theory | Taylor, convergence radius, exponential sums, Prony, Matrix Pencil, Hankel moments | Which properties of derivative ratios and families are already established? |
| Differential learning | Sobolev training, derivative matching and distillation | What is prior art for the value/derivative loss? |
| Compression | Wanda, structured pruning, OBS, SparseGPT, least-squares recovery, SliceGPT and related methods | What is the strongest comparable baseline under our exact protocol? |
| Optimization systems | Curvature approximations, K-FAC, profiling, kernel fusion | What benefit remains at fixed wall-clock cost? |

## Approximation and spectral identification

- de Boor, C. *A Practical Guide to Splines*. Springer.
- Padé approximation and rational approximation: the Padé approximation
  implementation and rank-deficient solve are compared in E03.
- Prony, R. (1795). "Essai expérimental et analytique". Historical
  exponential-sum moment method.
- Hua, Y. and Sarkar, T. K. (1990). "Matrix pencil method for estimating
  parameters of exponentially damped/undamped sinusoids in noise."
  *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 38(8),
  1417-1425.
- Golub, G. H. and Van Loan, C. F. *Matrix Computations*. Johns Hopkins
  University Press.

## Sparse reconstruction

- Mallat, S. G. and Zhang, Z. (1993). "Matching pursuits with time-frequency
  dictionaries." *IEEE Transactions on Signal Processing*, 41(12), 3397-3415.
- Tropp, J. A. (2004). "Greed is good: Algorithmic results for sparse
  approximation." *IEEE Transactions on Information Theory*, 50(10), 2231-2242.
- Tropp, J. A., Gilbert, A. C., and Strauss, M. J. (2006). "Algorithms for
  simultaneous sparse approximation." *IEEE Signal Processing Magazine*,
  23(3), 12-27. This is the simultaneous sparse-approximation reference;
  E05 uses an implementation-specific output-normalized greedy path.

## Neural-network pruning and reconstruction

- LeCun, Y., Denker, J. S., and Solla, S. A. (1989). "Optimal brain damage."
- Hassibi, B. and Stork, D. G. (1993). "Second order derivatives for network
  pruning: Optimal brain surgeon."
- Sun, M., Liu, Z., Bair, A., and Kolter, J. Z. (2023). "A Simple and Effective
  Pruning Approach for Large Language Models" (Wanda). *arXiv:2306.11695*.
- Frantar, E., Ashkboos, S., Hoefler, T., and Alistarh, D. (2023).
  "SparseGPT: Massive language models can be accurately pruned in one-shot."
  *Proceedings of ICML 2023*. No comparative claim is made in E01-E05.

## GELU and derivative-aware learning

- Hendrycks, D. and Gimpel, K. (2016). "Gaussian error linear units (GELUs)."
- Sobolev training and derivative matching are established approximate
  regression techniques. E05 deliberately does not use derivatives or
  differential signatures.

For each future comparative claim, record the primary source, assumptions,
model/dataset, baseline, budget, and exact metric before adding it to the
repository.
