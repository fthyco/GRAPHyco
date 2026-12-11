# GRAPHyco

PyTorch graph topology and gradient-flow telemetry.

FX mode extracts symbolic dependencies. Module fallback describes containment, not tensor dataflow. Runtime hooks record activations and gradients. Legacy structural scores are proxies, not causal importance estimates.

## Try it

Install the released package with `pip install graphyco`. For the development candidate, clone the repository and check out `mloss`, then run `python -m pip install -e .`. The separate `visual-release` branch is the scoped visualizer closure candidate; see [its status and limitations](docs/VISUALIZER_RELEASE.md). See [three runnable examples](examples/README.md) for structural analysis, training monitoring and portable HTML reports.

## Documentation and feedback

Start with the [documentation index](docs/INDEX.md). To evaluate the candidate, follow the [independent evaluation instructions](docs/MLOSS_QUICKSTART.md) and report a reproducible issue or feedback through GitHub. No independent adoption is claimed yet.

## Repository

- [MLOSS candidate quickstart and evaluation](docs/MLOSS_QUICKSTART.md) — candidate workflow and independent evaluation instructions
- [Contributing and feedback](CONTRIBUTING.md)
- [Citation metadata](CITATION.cff)
- [Usage](usage/README.md) — installation, monitoring, analysis, export and CLI
- [Technical documentation](docs/DOCUMENTATION.md) — architecture, API and metrics
- [Verification](verification/README.md) — tested behavior, performance and limits
- [CUDA status](verification/CUDA.md) — unverified GPU paths and required tests
- [Changelog](CHANGELOG.md) — release notes and migration

## Status

Published version 0.2.0 includes CPU-validated audit changes. The `mloss` branch prepares unreleased candidate 0.3.0rc1; build/test verification does not imply a PyPI release. CUDA AMP, GPU Inductor, multi-GPU NCCL and production GPU performance remain unverified.

License: MIT.
