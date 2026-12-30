# Development roadmap

**Experimental sequence E01–E05 is complete.** This closes the requested
controlled research demonstrations; it does not mark the separate CUDA,
GPT-2, profiling, or release milestones below as completed. No additional
experiment is part of this project closure.

The purpose of this roadmap is to develop a small reference implementation the author can explain, then use automated experimentation to scale the research. Do not optimize code before obtaining a correct reference and a measured bottleneck.

## Historical milestones (not current commitments)

| ID | Deliverable | Acceptance criterion | Main files |
| --- | --- | --- | --- |
| 1 | Environment and Git | Editable install and import test pass; Python/PyTorch/device versions recorded | pyproject.toml, docs/06_reproducibility.md |
| 2 | Activation derivatives | Exact GELU and, separately, tanh-GELU; values and derivatives through at least order 3 | activations.py |
| 3 | Jet extraction and verification | Analytic vs autograd/finite differences agree within declared tolerances; shape, dtype and device tests | jets.py, tests/ |
| 4 | Scalar signatures | Recurrence round-trip on nonzero sequences; denominator and convergence pitfalls demonstrated | signatures.py |
| 5 | Small MLP | Reconstruct an isolated GELU layer after a fixed mask; reproducible value-only baseline; known synthetic controls | pruning.py, experiments/mlp/ |
| 6 | Derivative-aware recovery | Matched 0/1/2/3-Jet comparison, tuned regularization, held-out data, randomized controls and equal-cost curves | reconstruction.py, experiments/ablations/ |
| 7 | Performance profiling | CPU and GPU timings with warmup, synchronization, shapes, dtype and a measured bottleneck | Historical future work; no profiling module is included |
| 8 | CUDA implementation | One justified kernel, numerical parity, reference comparison and transparent speed/memory measurement | Historical future work; no CUDA scaffold is included |
| 9 | GPT-2 reproduction | Fixed structured mask, disjoint document splits, matched budgets and independently repeatable metrics | Historical future work; no GPT-2 experiment is included |
| 10 | Release | Readable documentation, runnable minimal example, documented failures, verified figures, prior-art audit, license decision | README.md, docs/ |

The historical line-search notebook is a parallel documentation track, not a prerequisite for implementing activation derivatives.

## Historical notes from Milestone 2 planning

1. Write scalar formulas by hand for the exact GELU and its first three derivatives.
2. Implement vectorized versions in PyTorch in `activations.py`, preserving dtype/device and supporting arbitrary tensor shapes.
3. Implement the tanh approximation separately (GPT-2 uses a variant of it in the historical experiments; confirm the actual model config in reproduction).
4. Write a small demo with a scalar and a vector. Plot the functions if useful.
5. Commit only the activation implementation and its relevant documentation. Do not claim validation until Milestone 3.

**Questions to answer independently:** What is the distinction between an analytic derivative and a derivative of a numerical approximation? Why does an elementwise function permit a simple vectorized implementation? What changes if we run in float32 rather than float64?

## Historical notes from Milestone 3 planning

- Create test cases using float64, points near zero, both tails and ordinary random inputs.
- Compare each analytic order with PyTorch autograd. Use finite differences only with a suitable step and order-aware tolerance.
- Validate a directional jet on a known small network, including output shape and the factor from the input weight.
- Check zero directions, batches and CPU/GPU consistency where a compatible GPU build is available.
- Run the full tests locally. Record actual pass/fail.

## Milestone 6: scientific gate

The primary baseline is proximal Ridge with exactly the same data, structured mask, output layer and regularization tuning procedure. A derivative method must beat this baseline fairly, not merely a weaker older baseline. Report both gains and failures. Re-run each method at matched calibration tokens **and** matched wall-clock budgets. If the derivative objective provides no benefit, treat this as a valid result, not a reason to increase complexity unconditionally.

## Standard development loop

1. Choose one question and one measurable success criterion.
2. Read the mathematics and existing literature relevant to the question.
3. Write the simplest reference implementation personally; consult AI for API/syntax questions.
4. Debug and test before optimizing. Delegate repetitive debugging only when its learning value drops.
5. Run an independently specified experiment and log the configuration.
6. Review evidence, note failures and commit the logical change.
7. Optimize only operations shown to be bottlenecks.

## Ownership and agent boundaries

- Author: mathematical reference, small implementations, test design, performance analysis and interpretation.
- AI-assisted work: historical archive, large sweeps, boilerplate and documentation, with provenance.
- Experiments can be AI-generated, but their results must be checked. No autonomous changes to the stable branch without review.
- Keep a clear distinction between engineering milestones, learning exercises and potential research contributions.

## Definition of done

A milestone is complete when its code is committed, correctness tests pass, its output is traceable to a configuration and commit, and limitations are explained. Mark the status in the README and update this roadmap only after verifying the evidence.
