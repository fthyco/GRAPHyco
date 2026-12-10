# Structural Cartography (default demo)

The paper-inspired monochrome atlas is the current demo: Layered is selected by default, with Force-directed and Hybrid available. Open the `index.html` from the [successful cartography run](https://github.com/fthyco/GRAPHyco/actions/runs/48541313928). The atlas uses the exact stored node/edge identities from verified demo run 48537316736; the curved layered placement keeps Z monotonic in longest-path depth. Node radius increases with degree (capped), shape encodes purpose, and all edge endpoints are preserved. Annotation lines are not graph edges. Drag to rotate, scroll to zoom, inspect nodes, toggle direction arrows, and export SVG. No activation or gradient values are invented. The workflow checks all 75 graph/layout combinations in Chromium and exports 25 PNG/SVG plates. Source artifacts are subject to retention.

## Original 3D comparison (legacy)


25 graph views from MLOSS run [48524190165](https://github.com/fthyco/GRAPHyco/actions/runs/48524190165), three layouts each. Layered uses longest-path depth on Z; force-directed uses seeded 3D spring positions; hybrid uses seeded 2D spring positions plus depth. All directed endpoints are retained, with node inspector showing direction. A containment edge is not tensor dataflow. Original snapshots and replayed fixtures are labeled separately; replay is not proof of historical adjacency equality. No production source changes.

Download `graphyco-3d-topology-demo` from Actions and open its `index.html` offline. Includes four comparison PNGs, raw graphs, coordinates, topology hashes and dependency versions. The original artifact must remain accessible. To rerun locally after installing the archived wheel, torchvision, networkx 3.6.1, plotly 6.5.2, matplotlib and scikit-learn: `python demo/run.py /path/to/unzipped-evidence output`.
