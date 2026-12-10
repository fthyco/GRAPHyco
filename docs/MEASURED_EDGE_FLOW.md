# Measured Edge Flow — implementation contract

Status: proposed production specification; local CPU proof of concept, not merged runtime functionality.

## Semantics

A symbolic FX edge is a directed dependency, not a physical wire. At a consumer boundary, record the actual direct tensor argument before consumer execution. At backward, record its gradient contribution before accumulation at the producer. The initial supported population is a single occurrence of a finite non-empty floating tensor per edge. Do not silently extrapolate to nested outputs, repeated argument occurrences, views with mutation, dynamic paths, containment edges, or non-finite tensors. A missing measurement is null, not zero. Repeated occurrences require port-level identity and a documented aggregation rule; their existing aggregate gradient is not sufficient to recover occurrence-level sensitivity.

For aligned tensor elements a and g, report F=RMS(a), B=RMS(g), C=RMS(a*g). C is a first-order sensitivity proxy to multiplicative perturbation of that edge, not causal importance, parameter update magnitude, or a third flowing tensor. Do not calculate C from the product of two RMS scalars. Record shapes, element counts, observed flags and reason codes. Non-finite values need explicit status. Preserve legacy backward-only edge records and label them correctly.

## Proposed additive report schema

Each trajectory observation contains step, loss if measured, topology reference, edge_flow keyed by stable directed dependency ID, and flow_events. Each edge_flow record contains forward_rms, backward_rms, contribution_rms, numel, shape, observed (forward/backward/contribution), status. Unsupported measurements are null. Forward events group dependencies observed at the same consumer boundary; backward events reflect recorded autograd hook callback order. Events record ordering rather than claiming wall-clock transfer duration. Future event timestamp support must distinguish CPU dispatch, synchronized device timings and the profiler clock. Loss, backward and optimizer boundaries must not be inferred from arbitrary animation time.

## Rendering

Default layout Layered; alternative layouts remain selectable. One compact responsive toolbar. Fit aspect ratio without distortion. Levels: full graph, depth focus, neighborhood, edge inspector, future verified hierarchical module grouping. Preserve all original endpoints in the detailed view. For real hierarchy aggregation, report member counts and the exact aggregation rule; never present a containment edge as tensor dataflow.

Use separate controls for training step and within-step event. Forward pulse source to consumer; backward pulse consumer to source. Animate only recorded nonzero events. Zero is measured, missing is dashed/unavailable; an unsupported edge has no pulse. Contribution is static magnitude, no invented direction. Node color and size encode explicitly selected metrics; edge width/color encode measured magnitude with an identified fixed per-report scale and legend. Playback duration and interpolation are display conventions, not execution speed. Same payload, event index, interpolation fraction, layout and camera yield the same frame. Live mode must freeze a declared scale or explicitly announce a scale change. Keep normalized scale independent of selected step or focus; maintain exact raw values in inspector. No synthetic jitter or inferred edge values from node metrics.

## Validation gates before production

1. Analytic fan-out x*2+x*3: branch gradients 2 and 3 before accumulation, input gradient 5; compare all RMS fields to direct tensor calculations. Extend to repeated argument occurrences, broadcasting, nested outputs and missing/nonfinite cases.
2. Native parity: outputs, loss, input and parameter gradients, buffers, optimizer state and parameters after updates; fixed seeds and declared tolerances. Compare with the original unmodified model when claiming original-model support. Run CPU and physical CUDA independently.
3. Real model pilot: ResNet18, then DenseNet121. Existing EdgeAutogradHook returns a view and conflicts with some in-place consumers. No automatic disabling of in-place operations in production. An explicitly out-of-place fixture can establish a limited proof of concept, not compatibility of the original graph.
4. Verify event provenance, exact edge identities, values, direction, fixed scales, zero/missing distinctions, reproducible event frames, focus, zoom, browser and Qt, export, screen ratios, and legacy reports.
5. Measure incremental runtime and memory cost; avoid retaining unnecessary tensor clones, bound history, document coverage and unsupported cases. Separate raw measurements from visualization and test the new feature before merging.

Local proof of concept (CPU, Torch 2.10.0, torchvision 0.25.0, wheel from candidate 842cedf3ddfd3bf90cbc1f750d9bc150a39a3618): ResNet18 10-class head, 71 nodes, 78 edges, eight Digits training steps, SGD 0.01, batch 8, seed 42, explicitly out-of-place ReLU fixture. 78/78 direct edge measurements per step for all three metrics. Compared with an uninstrumented copy of the same out-of-place fixture: maximum absolute parameter-gradient and parameter-update discrepancies 0 in this run, output/input gradient and buffer parity asserted. Chromium compared 1872 scalar fields, checked fixed domains, sampled event identities, playback and four screen sizes. These observations are not a claim of production integration, original in-place compatibility, independent per-occurrence validation, or GPU timing accuracy.


## Cartographic rendering contract (replaces particle-based playback)

The visual identity is Structural Cartography: monochrome paper/ink or charcoal/light ink, thin base paths, compact toolbar, no traveling particles, no neon or multicolor ramps. Layered remains the default. Node radius encodes degree or an explicitly selected magnitude; node fill encodes a selected measured metric; missing values retain dashed outlines.

- Every directed dependency has one base path. A positive observed RMS adds a full-length overlay on exactly the same geometry; zero has no overlay, missing is dashed. Overlays are decorative render layers, never extra graph edges.
- Let z = log1p(v/k)/log1p(M/k), clamped to [0,1], with M the maximum and k the 10th percentile of positive observations for that metric over the report. The preview uses overlay width 0.35 + 2.4z CSS pixels and opacity 0.18 + 0.82z before focus attenuation. This preserves ordering, not a linear physical magnitude scale. Raw values are available in the inspector.
- Forward and backward overlays use an endpoint-anchored SVG gradient from 28% ink alpha through 62% to 100%, reversed for backward. This is a direction convention, not a spatial measurement or a gradient of tensor magnitude along an edge. Contribution uses a uniform overlay, no directional gradient.
- Whole-step scope shows all recorded positive edges. Current-event scope emphasizes the complete lines in the recorded event and attenuates other overlays to 7.5% of their normal opacity. The event replay changes emphasis only, never moves a point. The replay interval is illustrative, not a measured propagation duration.
- Full graph, depth-band and neighborhood focus retain graph identity. Focus attenuation must not rescale the measurements. Real hierarchical aggregation remains a separate future gate.
- Use responsive aspect-preserving fitting, cursor-centered zoom, light/dark/system themes, optional annotations and a compact toolbar; no invented measurement channels.

Local visual preview validated against the existing 8-step ResNet18 out-of-place fixture: 71 nodes, 78 original edges, 1872 displayed scalar comparisons, 48 sampled forward/backward event selections, exact overlay geometry and endpoint direction checks, fixed per-report domains, no particle elements, four viewport sizes. This is a local renderer proof of concept only; production integration and the original-model in-place compatibility gate remain open.


## DenseNet121 and mode separation — local follow-up

The primary view selector is reduced to Structure (default), Forward flow, Backward flow, and Contribution. Layout and detail level are orthogonal to measurement semantics. Structure has no measured edge overlay. Forward presets the activation node overlay; Backward presets gradient; Contribution defaults to hollow structural nodes with a directionless sensitivity overlay. Advanced node overlay and size are optional inspector controls. Event controls appear only for Forward/Backward with recorded events. Step and event playback are mutually exclusive. For graphs above 250 nodes, measured edge overlay width is 0.25 + 1.25z CSS pixels and opacity 0.12 + 0.66z before focus attenuation, retaining a fixed report-wide scale. No synthetic particles.

Local DenseNet121 (6,964,106 parameters, 433 FX nodes, 967 directed dependencies): 8 SGD training steps, Digits resized to 32x32 RGB, batch 8, seed 42, two CPU threads. Compared original native in-place model with explicitly out-of-place FX node-only and measured-flow fixtures; all logits, loss, input gradients, parameter gradients, updated parameters and buffers matched exactly in these eight steps. All 967 edges measured in all three channels each step. Median elapsed seconds per step, excluding first step: native 0.1674, node-only 0.2484, flow 0.4138. Rotating mode execution order, timings include forward/backward, applicable RMS reductions and optimizer update, exclude initialization and parity checks. These are single-environment pilot timings, not full library performance benchmarks; no peak memory or GPU benchmark. Explicit out-of-place transformations include module ReLUs and final functional ReLU in traced graph. This demonstrates parity for this fixture against original native execution, not general compatibility of original in-place instrumentation.

Local browser review: 23,208 edge scalar comparisons, four sampled event selections, all 433 nodes and 967 edges retained, no particle elements, fixed domains and four viewport sizes. This local preview is not shipped production implementation; promotion remains gated on original in-place instrumentation semantics, coverage, memory, and integration regression.
