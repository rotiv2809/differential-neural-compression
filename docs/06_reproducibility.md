# Reproducibility

## Environment
Record Python, PyTorch, CUDA runtime, driver, GPU, CPU, OS, package freeze and commit hash for each run.

## Run instructions
TODO: provide one minimal CPU reproduction, then a GPU benchmark. Use deterministic seeds when possible and document exceptions.

## Artifacts
Use results/manifest.csv. Keep raw large checkpoints and corpora outside Git, with model identifiers, dataset revisions, checksums and download instructions.

## Verification
Unit tests should cover analytical derivatives vs autograd/finite differences, shape and dtype handling, objective equivalence, baseline parity and numerical stability.
Benchmark timings with warmup and device synchronization where relevant.
