# MLOSS evaluation quickstart (candidate)

GRAPHyco analyzes neural architecture and training telemetry in a shared representation. FX describes symbolic operation dependencies; module mode describes registered containment, not actual execution edges. Exact graph metrics and legacy fixed-point proxies are separate contracts. See [metric contracts](METRIC_CONTRACTS.md) and [monitoring guide](../usage/MONITORING.md).

From a checkout of the candidate branch, install `python -m pip install -e .`. For a built wheel, use `python -m pip install path/to/graphyco.whl`. The published 0.2.0 version may not contain candidate features. Run [executable quickstart](../experiments/mloss/final/quickstart.py). It extracts a symbolic graph, computes centrality and graph-only node deletion loss, monitors five optimizer steps and exports bounded history. The optional `cpu_numpy` backend accelerates eligible dense CPU reductions; the default is unchanged. See [runtime evidence](../experiments/mloss/results/phase4c-summary.json). Actual CPU/GPU support differs; [CUDA status](../verification/CUDA.md) is not a GPU certification.

## Independent evaluation invitation
For genuine external evaluators: choose a PyTorch model you already use; install from the exact candidate commit, run static extraction, inspect graph provenance, monitor a short training loop, and export telemetry. Record Python/PyTorch version, model family, install time, whether you could complete each task without help, any unexpected behavior, and reproducible issue details. Do not send private model/data; a minimal reproduction is enough. Feedback is optional. The maintainer should record actual feedback with permission and distinguish internal from independent evaluations. No external evaluator or adoption is claimed by this document.

## Maintenance and release
Report reproducible bugs through [GitHub issues](https://github.com/fthyco/GRAPHyco/issues). The candidate is not released; verify distributions, document compatibility, choose a new version after review, then tag and publish only after approval. Preserve the historic release and reproducible evidence.
