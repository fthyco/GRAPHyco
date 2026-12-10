# Native accelerated cinematic performance — verified

Source: user-supplied complete raster(1).json, SHA256 9d0f18edcbebbf02cd01e03842b0bef1ba07291e5f56d19ae38b4f3006995e22. Reference report SHA256 f10641e7feece5fc43fa8e5fb13e27afdf6844454b66fd7f6b121affb8bc0f2b. Harness candidate 65f05aab8c13c1295b7c30f73c4622a2dca259fe (head at verification; report itself from prior reference artifact). Native full Chromium headless, version 160.0.8195.19, 1920x1080, three ten-second trials per backend. Renderer preflight and active WebGL context both report ANGLE (AMD, AMD Radeon Graphics (radeonsi renoir ACO), OpenGL ES 3.2). WebGL error zero; not SwiftShader. Every recorded callback visible and focused. Native launch uses --enable-gpu and the three background/occlusion throttling disable flags. Prior headed diagnostic and rejected SwiftShader attempt remain separate.

| Backend | Trial | rAF P50 ms | rAF P95 ms | work P50 ms | work P95 ms | Late % | intervals | Aggregate callbacks/s | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Idle | 1 | 16.7 | 16.8 | 0 | 0 | 0 | 601 | 60.00 | pass |
| Idle | 2 | 16.7 | 16.8 | 0 | 0 | 0 | 601 | 60.00 | pass |
| Idle | 3 | 16.7 | 16.8 | 0 | 0 | 0 | 601 | 60.00 | pass |
| SVG | 1 | 50 | 66.6 | 23 | 28.1 | 100 | 204 | 20.30 | fail |
| SVG | 2 | 50 | 66.6 | 22.8 | 29.1 | 100 | 200 | 19.93 | fail |
| SVG | 3 | 50 | 66.7 | 23.2 | 30.7 | 100 | 200 | 19.90 | fail |
| Canvas2D | 1 | 16.7 | 33.3 | 7 | 7.9 | 7.899 | 557 | 55.61 | fail |
| Canvas2D | 2 | 16.7 | 33.3 | 7 | 7.6 | 7.130 | 561 | 56.01 | fail |
| Canvas2D | 3 | 16.7 | 33.3 | 6.9 | 7.5 | 5.439 | 570 | 56.91 | fail |
| WebGL2 | 1 | 16.7 | 16.7 | 1.9 | 2.4 | 0 | 601 | 60.00 | pass |
| WebGL2 | 2 | 16.7 | 16.7 | 1.8 | 2.2 | 0 | 601 | 60.00 | pass |
| WebGL2 | 3 | 16.7 | 16.7 | 1.8 | 2.1 | 0 | 601 | 60.00 | pass |

Aggregate callback rate = 1000*n/sum(intervals), not reciprocal of median. Late means >25 ms. All-trials target: median <=17.5ms, p95 <=25ms, late <=5%. Idle and WebGL2 passed in all three trials. Canvas and SVG did not. Total WebGL intervals 1803, zero late. Submission diagnostics: 1934 edge instances, 433 node instances, 151488 bytes, 70 curve vertices, instanced shader. Five shared semantic parity states at 0, 1.25, 3.25, 7.5, 12.5 seconds passed with 433 nodes/967 edges; same-backend deterministic raster/nonblank checks and context loss fallback passed; browser errors empty. Native frame-clock gate is met on this one report and hardware configuration. This does not establish physical monitor scanout or end-to-end GPU completion timing, nor broader hardware/model parity. Raw source remains in supplied file, not mirrored here; preserve it separately.

Decision: WebGL2 selected as leading cinematic backend for the next visual-acceptance phase. SVG remains scientific/inspection default, Canvas2D fallback candidate. No default promotion until actual visual equivalence/quality review (including dark/light, forward/backward/contribution, missing and negative edges, glyph strokes and dashed caps), context loss and export verification. Prior WebGL approximations remain documented. Full CIFAR-10 ResNet34 training and permanent artifact archival remain outstanding. Software regression for the latest harness was still running at verification (48672895081); do not claim its completion yet.
