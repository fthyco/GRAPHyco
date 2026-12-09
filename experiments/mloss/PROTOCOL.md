# MLOSS Phase 0 — frozen baseline

Baseline: `v0.2.0`, `32f586fe557e4bfff82c572c46b62a4aa0652672`. Working branch: `mloss`. All baseline executions must check out the immutable SHA, not the evolving branch. Production source and main are unchanged.

## Baseline evidence
- P0-INV: tracked-file inventory, public API and metric/extractor inventory inputs, environment and dependency metadata.
- P0-TEST: unchanged suite on Python 3.9–3.13, CPU PyTorch, whole-package and core line/branch coverage, JUnit XML, skip reasons. GUI is separately scoped; no GPU certification.
- P0-PKG: wheel and sdist build and separate install/import/FX smoke from outside checkout; dependency checks. This is a base-package smoke, not certification of all extras or platforms.
- P0-PERF: reproduce existing CPU performance scripts, retaining raw JSON and logs (performance matrix: widths 16/64/256, two repetitions, 45 steps, warmup 8; family probe: 12 steps, warmup 4; graph scaling existing defaults). These are historical-protocol baseline measurements, not the later five-repeat confirmatory campaign.
- P0-QUAL: static correctness/security audit. Report findings rather than silently suppressing them.

Artifacts record the baseline SHA, Python/Torch versions, runner and dependency inventory. Each failure or skip remains visible; a green smoke test is not a release certification. Historical 141 passing/4 skipped and overhead figures are not new results. Coverage targets (95% line/90% branch core) apply to later remediation, not retrospective baseline gating.

## Subsequent phases
A: independently validate graph/metric contracts, extraction, controlled graph families, perturbations and a bounded structural-functional case.
B: remediate measured quality gaps, compatibility, packaging, resource use and monitoring transparency.
C: compare matched semantics against NetworkX/FX, NASGraph, DeepDataProfiler, TorchLens/Comgra and the FX+NetworkX+hooks composite; document useful bottleneck, architectural and structural-functional workflows.
D: documentation, contribution/maintenance practices, genuine independent evaluation, MLOSS paper and cover letter.
Before confirmation, freeze exact generator seeds, cases, comparator revisions, metric endpoints, tolerances and intervention budgets. Do not tune on confirmation cases. Physical GPU gates remain unverified until actual hardware evidence exists. PyPI trusted publishing configuration requires separate verification. Phase 0 is complete only after artifacts and failure dispositions are reviewed.
