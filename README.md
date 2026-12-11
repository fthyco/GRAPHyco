# GRAPHyco

PyTorch graph topology and gradient-flow telemetry.

FX mode extracts symbolic dependencies. Module fallback describes containment, not tensor dataflow. Runtime hooks record activations and gradients. Legacy structural scores are proxies, not causal importance estimates.

## Try it

Install the released package with `pip install graphyco`. For the latest development candidate, clone the repository (default branch `main`) and run `python -m pip install -e .`. See [its status and limitations](docs/VISUALIZER_RELEASE.md). The `mloss` branch retains the research and independent evaluation baseline. See [three runnable examples](examples/README.md) for structural analysis, training monitoring and portable HTML reports.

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

Published version 0.2.0 includes CPU-validated audit changes. The default branch `main` contains the consolidated, unpublished 0.3.0rc1 candidate. Its predecessor passed 290 CPU/Qt regression tests with three CUDA skips and the Python 3.9–3.13 package matrix; default-branch acceptance is tracked separately. Build/test verification does not imply a PyPI release. CUDA AMP, GPU Inductor, multi-GPU NCCL and production GPU performance remain unverified.

License: MIT.
