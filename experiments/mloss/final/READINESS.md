# MLOSS readiness review

Scientific campaign: [48377549228](https://github.com/fthyco/GRAPHyco/actions/runs/48377549228). All seven science jobs and evidence collector passed; original release job stopped at a Ruff F401 on an unused test import. Recovery [48378489801](https://github.com/fthyco/GRAPHyco/actions/runs/48378489801) passed at 5b09e3637ece0b3f422054f0df193eab52778463, with unchanged production source. The optimization repeat [48378489683](https://github.com/fthyco/GRAPHyco/actions/runs/48378489683) passed all six paired comparisons. See [final verification summary](../results/final-verification-summary.json) and [unified study results](../results/unified-campaign-summary.json).

## Completed internal gates
- Independent exact graph metric oracle; degree-matched motifs; six torchvision graph extraction profiles; native telemetry and TorchLens activation parity.
- Two trained Digits families, five seeds each, fixed held-out tests; synthetic functional study retained as a boundary condition.
- Matched composite baseline, specialized comparator probes, CPU graph scaling, real ResNet50 and TransformerEncoder training transparency.
- 202 tests passed; 4 skips (optional Qt in core job, physical CUDA); Qt separately passed. Core line 96.29%, branch 91.51%; whole package coverage remains distinct and needs review of raw final coverage report.
- Python 3.9–3.13 matrix on identical candidate production source, CPU Gloo/Inductor, bounded-history 2,000-step memory checks on both backends, lint/security checks, built wheel/sdist, installed quickstart/CLI/assets, selected relative links.

## Open before submission
1. Release a distinct reviewed version (currently candidate metadata still 0.2.0); verify package source license notices, source archive contents, supported-platform scope, and trusted publishing settings. No release or merge is authorized by this review.
2. Retain raw artifacts in a durable versioned archive beyond Actions retention. Do not describe transient logs as permanent reproducibility assets.
3. Obtain genuine external feedback; document actual community evidence in the cover letter. Internal experiments and repository metrics alone do not establish active use.
4. Review whole-package coverage (JMLR expects near 100%, not just core coverage), developer extension docs and contribution instructions; clarify support for Linux CPU versus untested platforms and physical CUDA.
5. Typeset and review manuscript using official JMLR format (up to four pages excluding references), verify bibliography and exact release link; prepare cover letter identifying MLOSS, license, version and genuine community evidence.

Official criteria: https://www.jmlr.org/mloss/mloss-info.html . Current status: internal CPU validation complete for executed protocols; submission readiness conditional on open items.
