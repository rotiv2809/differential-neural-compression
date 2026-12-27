# Results and limitations

## Evidence status

**No experimental results have yet been reproduced by the new reference repository.** The following is a summary of supplied historical reports, not a verified benchmark. Import scripts, configurations, metrics, seeds and source revisions before promoting a claim to reproduced status.

## Historical derivative-isolation report

| Question | Reported finding | Interpretation to test |
| --- | --- | --- |
| Does tuned 0-Jet Ridge recover the older gain? | Most at boundary layers, all or more at tested middle layers | Regularization was a major confound |
| Do genuine derivatives add value? | Modest 1-Jet PPL improvements of 0.207 (L0) and 0.100 (L11); no consistent m=2,3 gain in tested layers | Limited potential for first-order information |
| Do randomized features reproduce the gains? | Partial conditioning effects before fair lambda tuning, not comparable gains afterwards | Genuine directional information differs from conditioning |
| Does the method win at matched time? | At L6, reported 0-Jet with 8192 calibration tokens beat 3-Jet with 2048 tokens by 0.180 PPL at similar CPU cost | Higher-order cost can outweigh any per-token signal |

These numbers were supplied in a report summary and have not been independently checked here. They are not universal results about derivative-based training.

## Other historical findings to verify

- Complex and shared signature families often lost to simpler exponential components under matched real degrees of freedom.
- Group-level correlations did not ensure independent downstream subnetworks.
- Stronger global selection and least-squares baselines outperformed several cluster-merging variants.
- A GPT-2 structured pruning/hybrid recovery experiment reported PPL near 39.9 in one exploratory sequence. It is not a matched, untouched-test state-of-the-art claim and must not be used as evidence of superiority before an independent rerun.

## Limitations

Finite local jets do not guarantee global equivalence. Ratios may be unstable near zeros. Taylor evaluation has convergence/truncation limitations. Richer signatures increase parameter, solver and selection cost. Local neuron alignment does not imply independent training. Prior-art and benchmark comparability require a separate audit.

## New results

Add only after reproduction. Include uncertainty and failed runs, not merely the best checkpoint.

| Run ID | Claim | Evidence | Control | Status |
| --- | --- | --- | --- | --- |
| — | — | — | — | Not yet reproduced |

See [experimental protocol](04_experimental_protocol.md).
