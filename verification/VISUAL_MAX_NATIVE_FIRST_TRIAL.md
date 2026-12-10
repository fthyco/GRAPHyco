# Native graphics first desktop trial — incomplete performance acceptance

User-supplied raster.json, report SHA256 f10641e7feece5fc43fa8e5fb13e27afdf6844454b66fd7f6b121affb8bc0f2b. 1920x1080, headed Chromium 160.0.8195.19, renderer reported ANGLE (AMD, AMD Radeon Graphics (radeonsi renoir ACO), OpenGL ES 3.2), WebGL error 0, nonsoftware renderer identity check passed. Three trials per backend.

| Backend | Trial | rAF P50 ms | rAF P95 ms | work P50 ms | work P95 ms | Late % | Samples |
|---|---:|---:|---:|---:|---:|---:|---:|
| Idle | 1 | 8.3 | 41.6 | 0 | 0 | 6.14 | 929 |
| Idle | 2 | 8.3 | 8.4 | 0 | 0 | .95 | 1155 |
| Idle | 3 | 8.3 | 8.4 | 0 | 0 | 0 | 1198 |
| SVG | 1 | 1016.6 | 1033.2 | 28.05 | 59.3 | 100 | 13 |
| SVG | 2 | 1016.6 | 1016.7 | 26.4 | 29.8 | 100 | 10 |
| SVG | 3 | 1016.6 | 1016.7 | 26.2 | 30.2 | 100 | 10 |
| Canvas | 1 | 1016.6 | 1016.7 | 7.8 | 12.1 | 100 | 10 |
| Canvas | 2 | 1016.6 | 1016.7 | 8.3 | 11.9 | 100 | 10 |
| Canvas | 3 | 1016.65 | 1016.7 | 8.6 | 10.6 | 100 | 10 |
| WebGL | 1 | 1016.6 | 1016.7 | 2.2 | 4.1 | 100 | 10 |
| WebGL | 2 | 1016.6 | 1016.7 | 2.4 | 4.0 | 100 | 10 |
| WebGL | 3 | 1016.6 | 1016.7 | 1.8 | 3.1 | 100 | 10 |

All five tested semantic states passed (433 nodes, 967 edges), context-loss fallback passed, no browser errors. WebGL submission 1934 edge instances + 433 node instances, 151488 bytes. Work timings reflect synchronous CPU submission, not GPU completion. Near-identical ~1016.6 ms frame intervals across all three renderers strongly suggest a common browser scheduling/visibility constraint; the exact cause was not instrumented. No active backend passed. The idle control also failed the all-trials gate. The run is retained as diagnostic evidence, not an FPS comparison or display certification. Native headless repeat with the same report, refusing software fallback, is the next isolation test. No source renderer changes or gate relaxation. Raw user file remains external to this summary.