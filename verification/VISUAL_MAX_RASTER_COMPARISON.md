# V4 verified raster comparison — run 48651053524

Candidate 207a363b0ba7392e4cff84aa18fde7b474e1b2a5; all implemented gates passed, including 278 tests, 3 CUDA skips, 2 warnings. Full training skipped. Evidence artifact https://github.com/fthyco/GRAPHyco/actions/runs/48651053524/artifacts/16460746600, SHA256 b4845f3525dcc2489f4e0644d76d8be2ea7dfbfdd21b1d75d491038dcbfa1153; expiry 2027-03-10. Full binary mirror remains outstanding.

Focused 1920x1080, Chromium ANGLE SwiftShader software rendering, same DenseNet121 (433 nodes, 967 edges):
| Backend | rAF median ms | rAF p95 ms | work median ms | late fraction | interval samples |
|---|---:|---:|---:|---:|---:|
| Idle | 16.7 | 16.7 | 0 | .00415 | 241 |
| SVG | 83.4 | 900 | 44 | 1 | 15 |
| Canvas2D | 33.4 | 66.6 | 13.6 | .8782 | 156 |
| WebGL2 software | 150 | 183.3 | 153.6 | 1 | 42 |

The SVG p95 is especially unstable with only 15 samples. All active backends missed target; no physical GPU certification. Five matching scene states, deterministic raster/nonblank checks and WebGL context loss fallback passed. These checks establish shared scene semantics, not complete pixel equivalence between renderers.

Decision: retain SVG as scientific default and Canvas as the best measured cinematic option. Do not promote WebGL2 software result. Next candidate eliminates CPU expansion of 32-segment curves with one 64-byte instance per curve/glyph and shader tessellation; the previous CPU-tessellated implementation remains available in this pinned commit for comparison. The new implementation is unverified until CI; approximate dashed caps and node dashed strokes remain limitations. No relaxation of performance target or assumption of GPU availability.
