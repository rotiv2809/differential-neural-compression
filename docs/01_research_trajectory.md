# Research trajectory

This is a retrospective, not a chronological proof of originality. Historical details and quantitative claims must be checked against archived scripts and reports.

| Phase | Question and approach | Lesson / next question |
| --- | --- | --- |
| 1. Exponential line search | Could local function values and first derivatives fit a more useful line-search model than a simple acceptance rule? | Promising exploratory comparisons motivated the study of higher derivative information. No controlled superiority claim is made here. |
| 2. Scalar signatures | Could relationships between successive derivatives encode functional growth? Introduced ratios and log-ratios, and examined asymptotic families. | A transformed representation can expose recurring patterns but has singularities, scale ambiguities and stability constraints. |
| 3. Families, interactions and kernels | Explored power/exponential/mixed decays, interactions under sums, greedy selection and shared dictionaries. | More flexible families may reduce the number of components without improving approximation at equal parameter/compute budget. |
| 4. Neural layers | Extended local information to directional derivatives and tensor contractions; tested known GELU activations and grouping of neurons. | The neural output lives in multiple directions; local alignment does not imply a globally independent subnetwork. |
| 5. GPT-2 recovery | Tested structured pruning, analytic recovery, EMA, jets and hybrid AdamW recovery on exploratory calibration schedules. | Encouraging point results required matched baselines, unbiased validation and compute accounting. |
| 6. Prior-art review and falsification | Compared signatures with standard approximation methods; tested matched optimizers, controls and layer structure. | Several attractive initial interpretations became unsupported; existing mathematical objects and methods must be cited. |
| 7. Derivative isolation | Compared tuned 0-Jet proximal Ridge against genuine and randomized derivatives, including equal-time controls. | Reported evidence limits the benefit mainly to first-order information at some boundary layers in this setting. |
| 8. Reproducible reference implementation | Rebuild smaller mathematical examples and matched baselines before importing historical claims. | Current phase: engineering, learning and controlled scientific reproduction. |

## For each archived experiment

Record: original date, hypothesis, code/data provenance, model, input/calibration split, experiment configuration, results, flaws, and what changed next. Keep exploratory conclusions explicitly labeled. Do not retroactively label an earlier result a fair benchmark if the protocol was not controlled.

The research question evolved; its value is not contingent on every early hypothesis being true.
