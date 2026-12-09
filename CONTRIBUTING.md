# Contributing to GRAPHyco

Start with the [usage guide](usage/README.md), [metric contracts](docs/METRIC_CONTRACTS.md) and [candidate evaluation guide](docs/MLOSS_QUICKSTART.md).

## Local development

Use Python 3.9–3.13 and install the PyTorch distribution appropriate for your machine first. Then:

```bash
git clone https://github.com/fthyco/GRAPHyco.git
cd GRAPHyco
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -ra
```

Optional Qt tests need `.[gui,dev]`, a display (or Xvfb on Linux), and a secure QtWebEngine sandbox. Never disable the sandbox to make CI pass. Physical CUDA and NCCL require real compatible hardware; CPU runs cannot certify them.

## Changes and reviews

Open an issue describing the problem, versions, expected behavior, actual behavior and a minimal runnable reproduction. For changes, use a focused branch, add regression tests, and document compatibility implications. Keep numerical metric contracts and provenance explicit; a symbolic FX edge is not a verified runtime edge, and missing gradients are not measured zeros. Do not change historical formulas silently. Run `ruff check --select E4,E7,E9,F src tests benchmarks` and the relevant tests. For performance claims, include matched inputs, versions, warmups, repeated timings and parity checks.

Contributions are reviewed by the maintainer and licensed under the repository's [MIT license](LICENSE). Do not attach private datasets, model weights, credentials, or proprietary code. Use GitHub issues for reproducible feedback. External evaluation is voluntary; no prior usage is assumed.
