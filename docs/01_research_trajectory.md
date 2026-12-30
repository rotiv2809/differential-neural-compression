# Research trajectory

This is a retrospective, not a chronological proof of originality. Historical
details and quantitative claims must be checked against scripts and reports.
The completed controlled sequence is E01-E05.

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

## Completed experimental sequence

### E01-E03: local derivative representations

E01 established analytical signature identities and conditioning limitations.
E02 compared spectral identification, signature nonlinear fitting, and
derivative fitting for exponential mixtures. E03 compared signature-family
and Taylor-coefficient optimization on heterogeneous analytic functions.
Its main lesson was that richer descriptors can improve selected targets
without demonstrating general superiority over established spectral or Padé
reconstruction.

### E03-B: structural descriptors

E03-B tested whether derivative-derived descriptors organize functions for
shared-basis selection. D3 $M_n-1$ signatures gave the best family
classification in the tested run, but stronger family classification did not
produce consistently smaller held-out basis-transfer penalties. D5
scale-canonical Taylor coefficients controlled for the same amplitude/scale
degrees of freedom with conventional coefficient arithmetic.

### E04: shared functional reconstruction

E04 moved from scalar descriptor classification to vector-valued sparse
reconstruction from a fixed 129-atom analytic dictionary. It compared
independent, deduplicated, joint, and oracle-like controls across physical
support, serialized bytes, and estimated work. A post-run correction established
paired Q50 benefit for B2 over B1 in 206/540 cases, but no universal winner.

### E05: small neural-layer reconstruction

E05 applied joint and independent atom selection to the original hidden atoms
of 15 frozen 4-24-3 exact-GELU teachers: three regimes with five seeds. It
used 128, 512, and 2048 calibration observations, held-out ID/OOD tests,
matched neuron/storage/work/tolerance constraints, compact exports, and dense
CPU timing. Joint selection helped in selected teacher/budget pairs, while
independent/deduplicated and activation-aware baselines remained competitive.

## For each archived experiment

Record: original date, hypothesis, code/data provenance, model, input/calibration split, experiment configuration, results, flaws, and what changed next. Keep exploratory conclusions explicitly labeled. Do not retroactively label an earlier result a fair benchmark if the protocol was not controlled.

The research question evolved; its value is not contingent on every early hypothesis being true.
