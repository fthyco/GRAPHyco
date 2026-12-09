# GRAPHyco: Structural and Functional Analysis of Neural Networks in PyTorch

Muhammad Fathy

**Working manuscript — not a typeset submission.** Candidate software is available at https://github.com/fthyco/GRAPHyco (MIT). Release identifier and community evidence must be updated before submission.

## Abstract

Understanding a neural network involves both the organization of its computational dependencies and the behavior of its activations and gradients during learning. GRAPHyco is an open-source PyTorch toolkit that provides structural graph analysis and runtime telemetry in a common, queryable representation. It distinguishes symbolic operation dependencies from module containment, exposes exact graph measures alongside explicitly documented structural proxies, and records bounded trajectories of activation and gradient statistics. We validate the exact graph measures against NetworkX, examine graph extraction across six torchvision architectures, and compare module-level observations against native PyTorch hooks and TorchLens. Studies on controlled graphs and trained handwritten-digit classifiers illustrate why structural and functional evidence should be interpreted together. The software provides a Python API, JSON export, command-line queries and an optional desktop interface. CPU validation includes 202 passing tests, training parity under two-process Gloo and CPU Inductor, and bounded-history monitoring.

## 1. Introduction

A network's architecture determines possible computational relationships, whereas its learned parameters and task determine how those relationships are used. Studying the former alone can overlook task-specific behavior; studying tensor statistics alone can obscure the architectural context of an observation. GRAPHyco supports joint investigation of these two aspects without requiring a new training algorithm. Its contribution is a reusable analysis workflow and its tested contracts, rather than a new centrality algorithm or a universally valid importance score.

Related tools address overlapping problems. PyTorch FX exposes symbolic operations, NetworkX supplies graph algorithms, and hooks observe tensors during execution. TorchLens provides executed-operation traces and activation analysis [1]. Comgra supports training diagnostics and registered tensor/gradient recordings [2]. DeepDataProfiler examines data-conditioned influential neurons and connections [3]. GRAPHyco focuses on a consistent representation for structural measures and temporal functional observations. These approaches are complementary; differences in graph granularity prevent a universal comparison of graph sizes or importance scores.

## 2. Software design

For a supported FX trace, GRAPHyco constructs a directed graph of symbolic operation identities and dependencies. A fallback derived from the module hierarchy instead represents containment. Provenance explicitly distinguishes these representations; neither a symbolic trace nor a containment edge is claimed to be a verified runtime dependency. The graph state records nodes, edges, capacity, and structural invariants. Separate identity and observation policies preserve inactive identities without treating missing activations as observed zeros.

Exact directed betweenness measures the fraction of shortest paths through an intermediate node. Reachability ablation measures the fraction of previously reachable ordered pairs of surviving endpoints that become disconnected after deleting a vertex. Repeated edges are collapsed and self loops are ignored for these exact metrics. Legacy degree-based and fixed-point diagnostics have distinct definitions and should not be interpreted as exact graph-theoretic centrality or causal estimates.

Runtime observers record detached activation and gradient summaries including RMS, dispersion, and non-finite fractions. FX mode can capture edge-level observations; module mode supports module-level telemetry without fabricating execution edges. The monitor records bounded training trajectories, while analysis functions summarize gradient attenuation, temporal behavior and relationships between structural and functional measurements. A CPU NumPy backend is optional for eligible finite tensors; unsupported inputs retain the historical CPU reduction path.

## 3. Usage

```python
from graphyco.bridge.torch_bridge import trace_to_graph
from graphyco.core.structural_reference import (
    directed_node_betweenness,
    pairwise_reachability_ablation_loss,
)
from graphyco.bridge.grad_bridge import LiveTrainingMonitor

graph = trace_to_graph(model)
centrality = directed_node_betweenness(graph)
deletion_loss = pairwise_reachability_ablation_loss(graph)

monitor = LiveTrainingMonitor(model, mode="trace", max_history_steps=16)
try:
    for step, (x, y) in enumerate(loader):
        with monitor.observe(step):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    monitor.export_live_json("trajectory.json")
finally:
    monitor.close()
```

The same toolkit supports graph inspection, temporal monitoring and export; the model and optimizer remain under the user's control. The repository contains installation and metric documentation, a runnable quickstart and experiment protocols.

## 4. Evaluation

**Structural validity.** Across 4,406 exhaustive and randomized directed-graph cases, exact betweenness and reachability ablation agreed with independently constructed NetworkX references. Maximum observed absolute errors were 5.68e-14 (unnormalized betweenness), 8.33e-17 (normalized), and zero (reachability ablation). In five controlled degree-matched motif comparisons, exact measures separated redundant and crossed connectivity despite identical local degree-based profiles. The distinction arises from known graph measures, not a new centrality definition. Six torchvision architectures matched independently obtained FX node and edge sets, parameter counts and outputs; exact metrics were additionally checked on the two graphs under a registered 128-node limit.

**Structural and functional use cases.** A controlled synthetic study across 20 trained branch models found median Spearman correlation of 0.211 for betweenness, 0 for reachability ablation and 0.800 for gradient RMS with held-out zero-output intervention effects. A separate fixed-split Digits study (1,078 train, 359 calibration, 360 test) trained two four-branch model families across five seeds each. The median test accuracy was 96.39% for the MLP and 97.22% for the CNN. The table reports median within-model Spearman correlations between calibration scores and held-out cross-entropy changes after zeroing one branch. These are descriptive associations in two bounded model families, not causal guarantees or independent dataset replications.

| Score | MLP | CNN |
|---|---:|---:|
| Betweenness | 0.800 | 0.400 |
| Reachability ablation | 0.800 | 0.800 |
| Degree | 0.894 | 0.632 |
| Gradient RMS | 0.800 | 0.400 |
| Activation RMS × gradient RMS | 1.000 | 0.800 |
| Parameter count | 0.894 | -0.316 |
| Depth | -0.738 | -0.400 |

The contrast between tasks illustrates the value of examining structural and functional indicators jointly, not that combining them algorithmically improves predictions. The product of RMS values is a magnitude proxy, not an elementwise Taylor score.

**Comparison and resource use.** A matched-output comparison with FX, NetworkX and native hooks on three small CPU models reproduced symbolic graph identities, exact graph metrics and leaf activation/gradient RMS. Static task medians were 6–14% lower for GRAPHyco; joint task medians were 91–93% higher, with additional telemetry computed. TorchLens 2.20.0 and native hooks matched GRAPHyco activation RMS at 12 leaf boundaries with maximum absolute error 3.33e-16, including two data-dependent execution paths. Separate Comgra and DeepDataProfiler capability probes succeeded, but did not measure equivalent outputs or support a speed ranking.

On sparse chain-plus-skip graphs, legacy evaluation and perturbation profiling took median 0.235, 0.843, 3.302 and 13.412 ms at 32, 128, 512 and 2,048 nodes (five repetitions); this does not characterize the cost of exact graph metrics. Module monitoring on CPU ResNet50 (32 steps) and eight-layer TransformerEncoder (64 steps) preserved outputs, gradients, parameters and buffers within registered tolerances, at 2.51x and 3.58x measured training step cost. An optional CPU statistics backend yielded speedups in six paired comparisons across two runs (1.05–1.36x), with registered snapshot and training parity. Two 2,000-step bounded-history checks retained 16 snapshots and passed memory-growth guards.

## 5. Availability and limitations

GRAPHyco is MIT licensed with public source and issue tracking. The candidate passed 202 tests on CPU, with 96.29% line and 91.51% branch coverage of core, bridge and observer modules; these percentages are not whole-package coverage. Python 3.9–3.13, separate Qt smoke tests, wheel and source-distribution installation, CLI and quickstart checks, CPU Gloo and Inductor were exercised. Physical CUDA, broad platform compatibility, general causal attribution and independent community adoption are not established by these experiments. Exact graph algorithms are more costly than the legacy sparse-graph diagnostics, and symbolic tracing can fail under data-dependent control flow.

The reproducibility index is in `experiments/mloss/results/`. The reviewed public release, permanent raw evidence location and final source archive are pending.

## References (working bibliography)

[1] J. Taylor and N. Kriegeskorte. Extracting and visualizing hidden activations and computational graphs of PyTorch models with TorchLens. Scientific Reports, 2023. https://doi.org/10.1038/s41598-023-40807-0

[2] Comgra source repository. https://github.com/FlorianDietz/comgra (evaluated commit a85c9881482643e22578c92dbe7849220c83fdea).

[3] DeepDataProfiler source repository. https://github.com/pnnl/DeepDataProfiler (evaluated commit b08be1ead28e44befa5aaf71c6ea167a80d09c0a).

[4] PyTorch FX documentation. https://docs.pytorch.org/docs/stable/fx.html

[5] NetworkX documentation. https://networkx.org/documentation/stable/

[6] Scikit-learn Digits dataset documentation. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

Before submission: expand formal references for graph measures, PyTorch and dataset provenance; verify JMLR style and four-page body, add release identifier and permanent reproducibility links. The manuscript makes no fabricated user-adoption claim.
