# Changelog

## Visualizer closure — unreleased 0.3.0rc1 candidate

- Unified measured workspace and optional cinematic SVG/Canvas/WebGL2 backends, with retained geometry and deterministic presentation.
- Retired superseded demo workflows and scripts, consolidated historical evidence, and refactored shared observer initialization, snapshot capture, bounded history, queries, report construction and renderer assembly. Existing public contracts, original tests and package metadata are preserved.
- Native Radeon rAF evidence is configuration-specific. Full training and cinematic film are deferred. The consolidated predecessor passed 290 regression tests (3 CUDA skips), P0–P5, renderer/export acceptance and the five-version Python package matrix. Default-branch acceptance is tracked separately; no published version change.
- See [closure scope](docs/VISUALIZER_RELEASE.md) and [evidence](verification/VISUALIZER_EVIDENCE.md).

## 0.3.0rc1 — unreleased candidate

- Added optional CPU NumPy statistics backend with default behavior preserved.
- Corrected node identity validation (full-match IDs and dictionary key consistency).
- Corrected legacy metric descriptions in the desktop interface and retained Qt ownership for live-only pages.
- Isolated live diagnostic observations from preview passes, delayed backwards and failed steps; overlapping observation contexts are rejected. Only operations inside `observe_step` contribute to current health and bottleneck. Historical per-layer values remain last-observed values.
- Added runnable examples, contribution and citation guidance, and extended independent metric, software and compatibility evidence.
- CPU plus Qt suite at the pre-release-preparation head: 262 passed, three CUDA skips; whole package 98.08% line and 94.60% branch coverage. Candidate verification is pending. No GPU certification or independent adoption is claimed.

## 0.2.0 — 2026-11-19

Major audit and compatibility release. CPU-tested changes from audit stages 1–10.

### Changed

- Distinguish FX tensor-dataflow from module containment; avoid fabricated sibling dependencies.
- Add explicit identity and observation policies, preserving inactive identities without reporting their gradients as observed.
- Introduce mathematical and graph-fidelity regression oracles and stronger gradient/telemetry lifecycle checks.
- Bound monitoring history by default (128 snapshots); pass `max_history_steps=None` for unbounded history.
- Reuse transient indexed topology accounting in `evaluate()` and `perturbation_profile()`, preserving historical fixed-point integer outputs.
- Harden JSON renderer, desktop GUI sandbox behavior, CLI packaging, and supplied visualizer assets.
- Remove tracked tutorials notebooks; usage docs live under `usage/`, technical docs under `docs/`, test evidence and limitations under `verification/`.

### Compatibility / migration

- Module-mode graph topology represents containment; results from older sibling-order fallback are not directly comparable.
- `DynamicExecutionBridge.step` without an optimizer preserves the caller's prior parameter gradients.
- Historic unbounded monitoring trajectories now require `max_history_steps=None`.
- Renderer input validation is stricter; nonfinite telemetry is serialized as JSON null.
- Qt GUI no longer silently disables Chromium's sandbox; deployments must satisfy sandbox requirements.

### Verified

- Python 3.9–3.13: 141 passed and 4 skipped in each CPU core test matrix.
- Qt security: 3 passed. CPU Inductor, two-process Gloo DDP, packaging, code-quality gates and static topology oracle passed.
- 2,000-step bounded-history monitoring, 32-step ResNet50 and 64-step TransformerEncoder CPU test runs passed.
- Final-head evidence: [Package CI](https://github.com/fthyco/GRAPHyco/actions/runs/44442930548), [Quality / CPU](https://github.com/fthyco/GRAPHyco/actions/runs/44442930603), [Profiling / stress](https://github.com/fthyco/GRAPHyco/actions/runs/44442930988).

### Not verified / not claimed

- CUDA AMP, GPU Inductor, multi-GPU NCCL, GPU resource/throughput compatibility and production latency targets have **not** been certified.
- Static topology microbenchmark speedups are not training speedups. See [Verification](verification/README.md).
