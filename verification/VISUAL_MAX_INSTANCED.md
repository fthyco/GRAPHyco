# Instanced WebGL2 acceptance evidence

- Candidate: cb01a6da88dbbe72ad67651866a999094bf0e159
- Run: https://github.com/fthyco/GRAPHyco/actions/runs/48656583381 — sequential readiness job succeeded; full training skipped.
- Artifact: https://github.com/fthyco/GRAPHyco/actions/runs/48656583381/artifacts/16463191356
- SHA256: a656a859970554d8d2f716987aa3e011eb6589f6d8b87c2beee67a5b9ae559f3; 239940008 bytes; expires 2027-03-10. Binary artifact not permanently mirrored.
- Full regression: 278 passed, 3 CUDA skips, 2 warnings. V5 CPU two-update smoke and V6 Canvas offline export passed; not full training or final acceptance.
- DenseNet121 433 nodes/967 edges; five shared semantic states passed; deterministic nonblank raster and context-loss fallback passed; instanced count and upload assertions passed. These do not establish cross-backend pixel equivalence.

| Backend | rAF P50 ms | rAF P95 ms | work P50 ms | work P95 ms | late fraction | intervals |
|---|---:|---:|---:|---:|---:|---:|
| Idle | 16.7 | 16.7 | 0 | 0 | .00191 | 523 |
| SVG | 566.7 | 633.3 | 33.95 | 42.3 | 1 | 25 |
| Canvas2D | 33.3 | 50 | 9.8 | 14.3 | .71649 | 194 |
| Instanced WebGL2 | 83.3 | 100 | 1.9 | 4.3 | .76429 | 140 |

ANGLE SwiftShader software graphics, headless Chromium, 1920x1080. No backend passed the cinematic frame interval target. Compared with previous run 48651053524, WebGL synchronous CPU work fell from 153.6 ms to 1.9 ms (80.84x ratio across runs); rAF median fell from 150 to 83.3 ms. Between-run host/compositor variation is substantial (especially SVG), so this is not a controlled estimate of physical GPU speedup.

Next: test browser-native nonsoftware graphics on a suitable desktop, with same report and three repeated trials. Preserve SVG scientific default and Canvas cinematic option. No new rasterization approximation or default promotion in this step. Require all trials to pass unchanged median <=17.5 ms, p95 <=25 ms, late fraction <=5%; note separately whether idle meets the frame target. rAF callback measurements do not establish physical scanout or monitor refresh. Nonsoftware renderer string is a sanity check, not proof of hardware identity in isolation. Full training, aesthetic approval, broad cross-backend acceptance and consolidation remain outstanding.
