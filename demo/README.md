# 3D topology lab

25 graph views from MLOSS run [48524190165](https://github.com/fthyco/GRAPHyco/actions/runs/48524190165), three layouts each. Layered uses longest-path depth on Z; force-directed uses seeded 3D spring positions; hybrid uses seeded 2D spring positions plus depth. All directed endpoints are retained, with node inspector showing direction. A containment edge is not tensor dataflow. Original snapshots and replayed fixtures are labeled separately; replay is not proof of historical adjacency equality. No production source changes.

Download `graphyco-3d-topology-demo` from Actions and open its `index.html` offline. Includes four comparison PNGs, raw graphs, coordinates, topology hashes and dependency versions. The original artifact must remain accessible. To rerun locally after installing the archived wheel, torchvision, networkx 3.6.1, plotly 6.5.2, matplotlib and scikit-learn: `python demo/run.py /path/to/unzipped-evidence output`.
