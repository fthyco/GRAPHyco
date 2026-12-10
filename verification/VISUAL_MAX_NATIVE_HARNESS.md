# Native-graphics harness regression — verified CPU/software run

Candidate: 28685378c5c0daa254bf306795bc04f9bf3b318f.
Run: https://github.com/fthyco/GRAPHyco/actions/runs/48664029890
Artifact: https://github.com/fthyco/GRAPHyco/actions/runs/48664029890/artifacts/16464784179
SHA256: a34851701641afa27f26d9c6528abd9047e9d1e7a838852fd505cf9dd3e24db8. Expiry 2027-03-10; permanent binary mirror not yet established.
P0–P5 and V2–V7 implemented readiness checks succeeded; 278 tests passed, 3 CUDA skips, 2 warnings. Full training job skipped.

Focused 1920x1080 headless Chromium, ANGLE SwiftShader, DenseNet121 433 nodes/967 edges. One trial per backend; hardware mode not executed.

| Backend | rAF median ms | rAF p95 ms | CPU work median ms | CPU work p95 ms | Late fraction | Interval samples |
|---|---:|---:|---:|---:|---:|---:|
| Idle | 16.7 | 16.7 | 0 | 0 | .001946 | 514 |
| SVG | 625 | 683.3 | 27.4 | 33.4 | 1 | 24 |
| Canvas2D | 16.7 | 33.4 | 8.1 | 14.6 | .345361 | 194 |
| WebGL2 | 116.6 | 133.4 | 1.9 | 4.5 | .727273 | 110 |

No active backend meets the frozen timing gate. SVG has very few interval samples and marked between-run variability; rAF median does not equal aggregate FPS. Canvas median meets the interval target but p95 and late fraction do not. WebGL2 software synchronous work remains low; no physical GPU performance claim. Context-loss fallback passed.

The native graphics harness has passed regression in its software configuration, not its native configuration. Obtain actual native graphics results using docs/VISUAL_MAX_NATIVE_GRAPHICS.md; three repeated trials, same reference report, documented hardware and driver. Do not schedule more identical software runs solely to select the final renderer. Full training, visual sign-off, broader visual parity, permanent evidence archive and consolidation remain outstanding.
