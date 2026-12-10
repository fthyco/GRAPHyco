# Visualizer P0 contract and freeze record

Status: P0 partially implemented; local compatibility capture passed; remote CI and remaining P0 gates must be verified before P1. No core or production UI implementation changed by this freeze.

## Frozen references

- Immutable MLOSS baseline: d770f7167e2fa5460c60119ce8736da201348def.
- Installed visualizer candidate used in local compatibility check: 842cedf3ddfd3bf90cbc1f750d9bc150a39a3618.
- Integration audit at 5a198e1ec1f10f8d23e4d98e2a9f4501e8b44667.
- Prior graph oracle evidence: run 48524190165. Production visualizer evidence: run 48546740505. Transfer demo evidence: run 48563564576. These are distinct historical checks.
- Accepted clean mock SHA256 e31a56eaf5e76e18c3520b52f7298e090cd1aba78d783d424e5ed8161e3a2add; no brand block; paper/ink and dark inverse.
- Local reference bundle P0_reference_bundle.zip SHA256 45feb4b2d9fb66f9b7a08cbbd1826503ef4d5415aac7ab8cd934799d14f1592a; contains 42 files including 25 exact archived graph JSONs, mock and screenshots, DenseNet transfer data, audit scripts and results, baseline/candidate captures and manifest. Manifest SHA256 b90e1a2f22ab7c081c6b45a967a51541d5088c5848e6e48c2985224adae3dcf3. Bundle delivered separately; not committed as a repository asset. Do not assume remote access to it.
- Local environment Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0. Local capture SHA256 baseline 2b7a319e4b0a4a4862c55fa654f3e50c237e2f117ed7dc3d453c8dee438ab886; candidate 1556dc6ecadf73c8fd8b9e4d9542214878af78f830305373050f0720c5eaec24. 50 callable signatures, historical keys and values matched; additive report keys permitted. The local tests do not establish GPU/Qt parity.
- CI uses the immutable baseline checkout and the current candidate checkout in one pinned CPU environment, not expired Actions artifacts, for the compatibility capture. Primary numerical fixtures are generated from deterministic tensors, model seed and declared policy. CI records actual package versions and hashes. Exact compatibility capture checks old signatures strictly; any later additive optional parameter requires a reviewed update to the comparator retaining all original calling forms.

## Scientific contract (supersedes inconsistent demo wording)

1. The original core and metric_contracts.py definitions are authoritative. Preserve legacy keys and their exact numeric implementation. Structural proxies do not become graph-theoretic centrality, causal bottlenecks or model accuracy.
2. Library sensitivity ratio is gradient RMS / (activation RMS + 1e-8) when both stats exist. Historical transfer demo flattened ratio uses gradient RMS / activation RMS when activation RMS > 0. Keep historical payload unchanged and label its formula. New reports explicitly identify the formula version. Non-finite/missing measurements are not zero.
3. AnalysisPolicy() defaults to legacy_zero_fill; observed_only requires explicit opt-in. Use policy/population metadata to label metrics. Do not silently replace missing with zero in new visual overlays. Legacy flattened zero without observed flags is ambiguous, not evidence of measured zero. Module containment is not runtime dataflow.
4. extract_benchmark_json(model/bridge) may add seeded input noise and execute diagnostic backward without optimizer update. Its legacy API behavior is retained; label these diagnostic observations, not training updates. Distinguish step label, observation index, microbatch, fixed probe, pre/post-update, event index. QueryEngine legacy step argument is 1-based observation index (clamped), not necessarily the actual training step. Preserve this behavior; a new step-ID query must be additive. Legacy get_neighbors/get_siblings use serialized measured edge keys; use static_graph for structural neighbors in the new UI.
5. Forward RMS, backward per-occurrence RMS and contribution RMS(a*g) only when actually observed; preserve old aggregate backward-only records. New edge flow opt-in and versioned. Continuous full-line gradient and width/opacity, no moving particles. Gradients and animation are display conventions, not spatial/timing measurements. Delta requires comparable identities, units, series and baseline; missing or incomparable is N/A. Fixed per-series/per-metric normalization; focus never changes scale. New data contract must distinguish replay from native measured execution.

## Feature traceability matrix

Source paths relative to src/graphyco. Proposed UI locations are targets, not claims of current completion. Existing P0 regression captures API behavior and historical data; P1/P2/P3/P4/P5 own feature-specific acceptance tests.

| Feature | Authoritative source / serialized field | Proposed UI | Gate / unavailable |
|---|---|---|---|
| Node/edge identity, purpose, topology | core/primitives.py GraphState.to_dict; static_graph.nodes/edges, provenance; step.static_graph | graph, node/edge inspector | P1 exact identities and edge semantics; no inferred topology |
| Capacity, phase, debt | static_graph.capacity_vector, phase, structural_debt; core/evaluation.py | model analysis | P2 exact fields; unavailable if absent |
| Counts/density/coherence/bottleneck/resilience | core/evaluation.py evaluate; static_evaluation.node_count, edge_count, graph_density, connectivity_coherence, topological_bottleneck_ratio, structural_perturbation_resilience; summary aliases | model analysis | P2 fixed-point SCALE and original proxy labels |
| Dead ratio/cycle pressure/isolates/cycles/critical path density | static_evaluation.dead_ratio, cycle_pressure, isolated_nodes, critical_cycles, critical_path_density | model analysis and topology focus | P2 original definitions, no substitution |
| Fan balance/perturbation | static_evaluation.fan_balance, perturbation_profile | node overlay and inspector | P2 original metric contract |
| Reference graph metrics | core/structural_reference.py, metric_contracts.py REFERENCE_METRIC_DEFINITIONS | optional topology analysis | P2 opt-in, actual result required |
| Legacy reachability ablation | visualizer/query.py compute_ablation_map; ablation_validation | node inspector/analysis | P2 structural proxy, not training ablation |
| Activation, activation gradient, parameter gradient, sensitivity | observer/grad_observer.py DynamicNodeRecord; nodes nested stats and step nodes flat fields + observed | node overlay, inspector | P2 raw value/shape/population and legacy formula provenance |
| Dynamic edge attenuation | observer/grad_eval.py; dynamic_evaluation.attenuation and attenuation | edge inspector/analysis | P2 missing vs measured; no inferred full flow |
| Gradient bottleneck/concentration | dynamic_evaluation.bottleneck, summary.grad_bottleneck_gmax/bottleneck_node | model analysis, rank | P2 policy/population; not causal |
| Forward-backward alignment | dynamic_evaluation.alignment | model analysis | P2 policy/population |
| Topology-gradient correspondence | dynamic_evaluation.correspondence.node_categories + correlation/counts | categorical node overlay, analysis | P2 Type I-IV only if recorded; no invented category |
| Anomalies | dynamic_evaluation.anomalies | node inspector and analysis | P2 original thresholds/population |
| Temporal CV/stability | dynamic_evaluation.temporal | node overlay/inspector/analysis | P2 actual window and observation count; final-only label unless per-step metric exists |
| Identity/lifecycle/coverage | observer/analysis_policy.py; policy, identity metadata and metric populations in dynamic evaluation | inspector and analysis | P2 actual status; no inferred physical slot identity |
| Live snapshots | bridge/grad_bridge.py, visualizer/diagnostics.py, visualizer/gui.py | live timeline and health panel | P5 bounded history, real Qt/browser checks, no containment flow |
| Legacy query operations | visualizer/query.py QueryEngine/query_metrics | API; equivalent UI queries where sensible | P0 signatures/report regression, P2 semantics; preserve legacy positional step |
| Absolute, delta, event flow | future additive measured-edge contract; demo fields edge_flow/flow_events are experimental | primary mode, comparison, event timeline | P3 independent oracle and P4 renderer checks; no flow where unobserved |
| Layout/focus/search/inspect/export/import | visualizer/static and Renderer | workspace | P1/P4/P5 browser, security and cross-host tests |
| Old synthetic Multi-Neuron view | removed intentionally | none | no replacement without actual per-neuron measurement |

## Frozen negative cases and progress

The earlier mock audit found 16 passing and 4 failing checks. Freeze the negative cases (null edge shape inspector, unequal actual step spacing, clearing search selects arbitrary node, no type glyph distinction) plus 3 invalid shallow/hierarchy layouts and 1 attention overlap. Actual scripts and failure records are in the delivered bundle. P1 must port these to the integrated renderer and make them pass; P0 does not mark them fixed. Additional hardcoded model title/count and missing safe JSON import are known. The 25-graph archive and mock are locally frozen; still need durable repository-hosted fixtures or a verified artifact-independent regeneration path for the full browser matrix. The new compatibility job itself is artifact-independent.

Remaining P0 requirements: confirm remote pinned-environment job; establish durable shared fixture distribution and red-regression execution on candidate renderer; record browser version and expanded contract review. Only then mark P0 complete. Do not merge or claim final equivalence.
