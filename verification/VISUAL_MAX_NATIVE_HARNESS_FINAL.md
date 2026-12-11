# Native harness regression closure

Verified run [48672895081](https://github.com/fthyco/GRAPHyco/actions/runs/48672895081), tested commit 65f05aab8c13c1295b7c30f73c4622a2dca259fe. All implemented sequential P0–P5 and V2–V7 readiness steps succeeded. 278 passed, 3 skipped, 2 warnings. Full training job skipped.

Artifact [16471300938](https://github.com/fthyco/GRAPHyco/actions/runs/48672895081/artifacts/16471300938), SHA256 617cc595702786b4354a319a13ba751b54f0d54ccc6b76458fb0942bb341b883, 239949006 bytes, expires 2027-03-10. Permanent binary mirror not established.

Focused software configuration:
| Backend | rAF P50 ms | rAF P95 ms | CPU work P50 ms | CPU work P95 ms | Late % | Samples |
|---|---:|---:|---:|---:|---:|---:|
| Idle | 16.7 | 16.8 | 0 | 0 | 0.21 | 474 |
| SVG | 883.3 | 983.3 | 44.6 | 55.6 | 100 | 19 |
| Canvas2D | 33.5 | 66.6 | 15.8 | 20.9 | 92.82 | 195 |
| WebGL2 | 133.3 | 150.1 | 4.1 | 7.2 | 68.69 | 99 |

ANGLE SwiftShader; no active backend passed the software frame-clock gate. Context loss fallback passed. The SVG sample count is small and host variation substantial. This result is separate from the native Radeon acceptance documented in VISUAL_MAX_NATIVE_ACCELERATED.md. The native accelerated gate passed on the tested report/configuration; do not treat this software run as GPU evidence.

V5 CPU two-update smoke captured probe loss 8.95716381072998 -> 2.810577630996704; this is not full training or validation evidence. V6 offline export preflight passed, not final cinematic production. V7 readiness passed for implemented checks, not release approval. Scientific SVG default and optional WebGL2/Canvas are unchanged. Remaining: aesthetic/visual equivalence review, final export, full reference training, durable binary archiving, consolidation and release approval.
