# Visualizer acceptance and export utilities

These scripts are the active validation harness, not alternative renderers. The package in src/graphyco/visualizer is the single product implementation. Use the unified release acceptance workflow for P0–P5, motion and raster diagnostics, and measured reference export.

- freeze_visualizer_contract.py and regenerate_workspace_fixtures.py: immutable API and topology baseline.
- verify_production_visualizer.py, verify_workspace_contract.py, verify_workspace_measured_flow.py: browser and measurement acceptance.
- benchmark_workspace_release.py, verify_visual_max_motion.py, verify_visual_max_raster.py: retained geometry, performance and renderer evidence.
- visual_max_export.py: deterministic offline export from an actual self-contained workspace.

The superseded demo renderers and full training showcase are preserved at [the pre-cleanup revision](https://github.com/fthyco/GRAPHyco/tree/fe917abe43c7437745374ea2d656aa97f9397767), not active in this branch. See [release scope](../docs/VISUALIZER_RELEASE.md). 
