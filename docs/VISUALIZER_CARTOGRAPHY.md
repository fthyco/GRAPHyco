# Cartography visualizer migration (candidate)

The default Renderer uses the compact cartography interface in this branch. No new runtime dependencies; existing Python entrypoints and self-contained HTML export remain. Layered is the default, with deterministic seeded Force-directed and Hybrid options (a browser-side layout implementation, not identical to NetworkX demo coordinates). Cyclic graphs use SCC-condensation depth. All source directed edges and node identities are retained. No fabricated per-neuron values.

- Select Structure or a report metric; open the inspector for node details and the report summary. Recorded steps use their actual step identifiers. Static perturbation, type, and CV are report-scope values, not claimed to be per-step values.
- For new exports, per-step `observed` flags distinguish measured zero from unavailable observations; old flat zero values without such flags are ambiguous and rendered as unavailable. Earlier topology is included when different from the latest snapshot.
- Desktop live diagnostics use registered-module containment and exact module paths, not inferred FX call-site mappings. The live JS history is bounded at 256 observations. Loading a static report stops injecting diagnostics into that report. The existing native diagnostic and invariant tabs are retained.
- Light/Dark/System themes apply to the graph interface, not yet to all native Qt panels. The notebook embeds an isolated iframe (notebook frontend trust restrictions may apply).
- The old synthetic Multi-Neuron display is deliberately retired; it did not measure individual neurons.
- Exported SVG captures the current graph view. The old JSON schema is accepted. HTML export still uses the existing Renderer, with the existing safe JSON embedding and sandbox controls.

Validation: run the production visualizer integration workflow. It checks real extracted model data, old report import, missing/zero values, topology changes, 25 archived graphs in three layouts and both themes, cursor zoom, Qt live delivery, regression tests and wheel installation. This branch must not be promoted before reviewing the results. Browser-injection tests are not a substitute for native desktop and notebook verification.
