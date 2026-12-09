# Three runnable examples

These CPU examples use the Python API, without a GUI requirement or dataset download. Run from a checkout after installing `python -m pip install -e .`.

| Example | Command | Output |
|---|---|---|
| Structural analysis | `python examples/01_structure.py` | Symbolic provenance, exact betweenness and pairwise reachability deletion |
| Training monitoring | `python examples/02_monitoring.py` | Gradient concentration and bounded `trajectory.json` |
| Portable report | `python examples/03_export.py` | `benchmark.json` and `report.html` |

Open the HTML report locally. The structural scores do not prove causal neural importance. The legacy visualizer ablation score is a different single-source metric; see [contracts](../docs/METRIC_CONTRACTS.md). These examples are intentionally small, not performance benchmarks. For Colab, paste the scripts into cells after installing from the exact candidate commit. No tracked notebooks are added because the repository currently explicitly excludes them.

For feedback, use the [evaluation checklist](../docs/MLOSS_QUICKSTART.md) and [contribution guide](../CONTRIBUTING.md).
