# Related tools and comparison scope

| Tool | Primary purpose | Evaluation |
|---|---|---|
| PyTorch FX + NetworkX + native hooks | Symbolic dependency extraction, graph algorithms, tensor observations | Matched output/time comparison (Phase 3B) |
| TorchLens | Executed operation tracing and activations | Matched RMS and dynamic path checks (Phase 5A); no full capability ranking |
| Comgra | Training diagnostics and registered tensors/gradient recordings | Isolated recorder workflow probe |
| DeepDataProfiler | Data-conditioned influential neurons and connections | Isolated channel-profile probe |
| NASGraph | Training-free architecture search by graph properties | Literature scope only; no equivalent scoring task in current campaign |

Primary sources: https://github.com/johnmarktaylor91/torchlens ; https://github.com/FlorianDietz/comgra/tree/a85c9881482643e22578c92dbe7849220c83fdea ; https://github.com/pnnl/DeepDataProfiler/tree/b08be1ead28e44befa5aaf71c6ea167a80d09c0a ; https://github.com/Zhenhan-Huang/NASGraph-Public ; https://www.jmlr.org/mloss/mloss-info.html .

No universal feature exclusivity, superiority, or external adoption claim. A failed installation or API integration is a blocker, not an empirical defeat of a competitor.
