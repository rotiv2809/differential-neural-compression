# Authorship and provenance

This repository supports two related goals: personal technical mastery and rigorous research documentation.

| Area | Intended provenance |
| --- | --- |
| src/ and baseline numerical tests | Personally implemented and understood reference code, with AI help for questions as disclosed |
| cuda/ | Removed as unused scaffold; no CUDA implementation or result exists |
| experiments/ | E01/E02 implementations, tests and reports were AI-assisted; record origin, run evidence and verification |
| archive/ | Empty placeholder directories were removed; meaningful historical reports remain in `experiments/` and `results/` |
| docs/ | AI-assisted organization and drafting; mathematical and scientific claims need author review |
| results/ | Traceable to an actual run, report and metadata; record the source revision when available; no fabricated evidence |

For imported code, record original source, license, author/agent, date, modifications and validation. Cite external algorithms. Do not call AI-generated implementation personally written. Do not publish private data or third-party code without appropriate permission.

Before public release, select a license, review the credits, confirm model/data reuse conditions and remove sensitive artifacts.

The initial repository scaffold and this documentation draft were AI-assisted. The implementation and verification roadmap is intended to be completed by the author.

## E01–E05 provenance

The E01, E02, E03, and E03-B experiment implementations, tests, reports,
audit, and scientific analyses were produced with AI assistance. The analyses are
interpretations of the original execution reports, metadata, tables and
figures; they are not replacements for those records or claims of independent
human authorship. The [E01 analysis](../experiments/synthetic/e01_scientific_analysis.md),
[E02 analysis](../experiments/synthetic/e02_scientific_analysis.md), and
[E03 report](../experiments/synthetic/e03_report.md) and
[E03-B report](../experiments/synthetic/e03b_report.md) retain their scoped
verdicts and limitations. Original technical reports and result artifacts
remain available alongside them.

The E04 and E05 runners, tests, protocols, mathematical formulations,
reports, and result summaries were also produced with AI assistance in this
work session. Their conclusions are limited to the recorded synthetic
protocols and run artifacts. The E04 report includes a post-run paired
analysis correction computed from its existing CSV outputs; the E04
experiment itself was not rerun and its numerical result tables were not
modified.

## AI-assisted implementation boundary

AI assistance was used for repository organization, Python/NumPy/PyTorch
implementation, test scaffolding, report drafting, and sweep automation.
AI assistance does not replace author review or establish scientific validity.
The retained reports and result artifacts are the evidence; summaries should
not be treated as independently verified experimental claims.

For publication use, independently review:

- mathematical derivations and sign conventions,
- E04 paired and correction calculations,
- E05 method definitions and cost accounting,
- compact-model exports,
- all reported means, medians, win counts, and figures,
- third-party licensing and citation accuracy.

## Publication cleanup

The repository removed placeholder notebooks, the unimplemented profiling
module, unused CUDA scaffolding, empty archive directories, and redundant
`.gitkeep` files after confirming that they contained no substantive work and
had no remaining repository references. Meaningful reports, source runners,
diagnostic audits, test files, CSV/JSON/NPZ results, and figures were preserved.
