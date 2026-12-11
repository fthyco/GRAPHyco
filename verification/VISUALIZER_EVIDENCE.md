# Visualizer evidence archive

Historical records consolidated from [immutable pre-cleanup revision](https://github.com/fthyco/GRAPHyco/tree/fe917abe43c7437745374ea2d656aa97f9397767). Records preserve the claims and limitations as originally recorded; chronology is not a new independent validation. The current release candidate is subject to its own closure checks. Binary Actions archives are retention-limited, not permanent mirrors. Renderer work time and requestAnimationFrame intervals are not physical display scanout. Native hardware evidence applies only to the tested configuration. Original source records remain available at the pinned links.

---

## VISUAL_MAX_V0.md

[Original record](https://github.com/fthyco/GRAPHyco/blob/fe917abe43c7437745374ea2d656aa97f9397767/verification/VISUAL_MAX_V0.md)

### V0 acceptance record

- Candidate: 1e1118427027f237a5ef1c0c1908051ce7d52f3e.
- Workflow: https://github.com/fthyco/GRAPHyco/actions/runs/48627456057 (success).
- Artifact: https://github.com/fthyco/GRAPHyco/actions/runs/48627456057/artifacts/16445716165
- SHA256 of Actions artifact: 4ee7a878d25212fc8f4b55bd7118fa0b138de867d183011ec9ec1ce5c2d01697.
- Artifact expiry: 2027-03-10. This record is durable; the complete binary artifact is not yet durably mirrored.
- P0 through P5 passed, including P4 original identity assertion, 6 viewport-width regressions, equivalent checkpoint retention, real resize invalidation.
- Final full regression: 278 passed, 3 CUDA skips, 2 warnings. Qt/notebook/live history checks and wheel/sdist build succeeded.
- DenseNet121 browser synchronous update benchmark: median 30.4 ms, p95 46.5 ms (12 measurements); initial 260.28 ms. This does not measure presented frame rate.
- Structural stress: 10000 nodes / 50000 edges, all rendered, 4366.26 ms import/layout/render. Not a claim of interactive frame rate for this scale.
- Stable branch remains pinned to 5fac6e0272f17338ee44c26f35c102e7a71e0251.
- V0 accepted for tested CPU/Browser/Qt/Notebook scope. Physical GPU and permanent full artifact mirror remain outstanding. V1 must pass its own gates and visual review; V2-V7 are not started.


---

## VISUAL_MAX_V1.md

[Original record](https://github.com/fthyco/GRAPHyco/blob/fe917abe43c7437745374ea2d656aa97f9397767/verification/VISUAL_MAX_V1.md)

### V1 automated acceptance

Commit 4d718a307d4d3e9c8570f090404e4177b834a6ee; [run 48629224706](https://github.com/fthyco/GRAPHyco/actions/runs/48629224706) succeeded, P0–P5 all green. The user requested one integrated campaign; aesthetic acceptance is deferred to final interactive review. V1 automated acceptance is not a final visual sign-off.


---

## VISUAL_MAX_INTEGRATED_READINESS.md

[Original record](https://github.com/fthyco/GRAPHyco/blob/fe917abe43c7437745374ea2d656aa97f9397767/verification/VISUAL_MAX_INTEGRATED_READINESS.md)

### Visual Max integrated readiness — verified run

Candidate: ff55093fd6abce1e71791979bfae747d6f738972
Run: https://github.com/fthyco/GRAPHyco/actions/runs/48632627752
Artifact: https://github.com/fthyco/GRAPHyco/actions/runs/48632627752/artifacts/16451492963
Artifact digest: sha256:ce4bfbba658f360f4eff034617716b3b83ed1df5063a9e26447027566042d275
Artifact size: 239446796 bytes. Expiry: 2027-03-10. Full binary archive is not permanently mirrored.

## Verified
- All steps of sequential-acceptance succeeded; separate canonical-full-training job skipped.
- Full P5 suite: 278 passed, 3 CUDA skips, 2 warnings.
- DenseNet121 synchronous browser update median 21.75 ms; p95 36.4 ms; original gate <=100 ms met.
- Structural stress: 10,000 nodes / 50,000 edges all rendered in 3642.68 ms. Not a claim of interactive speed at this size.
- DenseNet121 cinematic motion: 433 nodes / 967 edges; retained camera, same renderer and deterministic seek checks passed; zero browser errors.
- Headless CPU SVG rAF interval, 268 samples: median 33.4 ms, p95 50.1 ms, p99 83.3 ms; fraction >25 ms = 0.973880597. Synchronous CPU work, 269 samples: median 19.7 ms, p95 26.3 ms, p99 67.7 ms. Cinematic performance target NOT met in this configuration. No physical display or GPU performance certification.
- CIFAR-10 ResNet34 CPU smoke: two optimizer updates; fixed probe at steps 0 and 2; probe CE 8.957161903381348 and 2.8105759620666504. These are diagnostic probe losses, not validation/test accuracy or evidence of full training.
- Same-renderer export smoke passed 120 frames at 1920x1080 and 60 fps, including deterministic representative frame checks. Offline encoding is distinct from interactive animation speed.

## Remaining gates
V0 pass; V1 automated pass, visual review outstanding. V2 retained SVG candidate, accelerated backend comparison outstanding. V3 presentation smoke pass, remaining interaction requirements not certified. V4 CPU measurements only, 60 fps target unmet here, physical reference outstanding. V5 smoke pass, full 100-epoch campaign not run. V6 export smoke pass, full canonical export outstanding. V7 packaging smoke pass, consolidation and final approval outstanding.

Recommended sequence: profile and implement retained camera/event-only fast paths or accelerated backend prototype with cross-backend identity and raw-value parity, remeasure on the same CPU reference and declared physical hardware, then run the frozen full training on a provisioned CUDA runner and export from the canonical report. Do not lower acceptance thresholds or merge/delete before acceptance.


---

## VISUAL_MAX_CANVAS.md

[Original record](https://github.com/fthyco/GRAPHyco/blob/fe917abe43c7437745374ea2d656aa97f9397767/verification/VISUAL_MAX_CANVAS.md)

### Canvas comparison — verified

Commit 841f655612090348c33289ae0ae9678aadf4a71b; [run 48641273789](https://github.com/fthyco/GRAPHyco/actions/runs/48641273789) succeeded for implemented tests, full GPU training skipped. Artifact [16456659119](https://github.com/fthyco/GRAPHyco/actions/runs/48641273789/artifacts/16456659119) sha256:143735d518a53ed6ac4aa5e624608ab87ce7efb8d7854bb24337ab0cafec8fb1; expiry 2027-03-10; durable binary mirror outstanding. 278 passed, 3 CUDA skips, 2 warnings. DenseNet121 (433/967), five matched camera states: exact tested SVG/Canvas identity, data, geometry and visual encoding; deterministic Canvas raster seek passed. Canvas export smoke passed 120 frames, 1080p60. Same-run SVG vs Canvas: median synchronous work 31.7 vs 6.6 ms, p95 38.6 vs 8.7 ms; median rAF 50.1 vs 33.3 ms, p95 66.7 vs 50.0 ms, late fraction 100% vs 93.98%. Neither passed the 60 Hz cinematic target. Prior SVG baseline 19.7 ms median synchronous work is from another run, not matched. No physical GPU evidence. P5 full-update p95 46.5 ms, original gate passed.


---

## VISUAL_MAX_RASTER_COMPARISON.md

[Original record](https://github.com/fthyco/GRAPHyco/blob/fe917abe43c7437745374ea2d656aa97f9397767/verification/VISUAL_MAX_RASTER_COMPARISON.md)

### V4 verified raster comparison — run 48651053524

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


---

## VISUAL_MAX_RASTER_RECOVERY.md

[Original record](https://github.com/fthyco/GRAPHyco/blob/fe917abe43c7437745374ea2d656aa97f9397767/verification/VISUAL_MAX_RASTER_RECOVERY.md)

### V4 raster diagnostic recovery

Run 48649082561 (candidate 9558308e32d01c7e82f5f59f8443890bcd555df6) failed in demo/verify_visual_max_raster.py line 45 with Playwright Locator.screenshot timeout while waiting for element stability, after P0–P5 and the existing SVG/Canvas motion test succeeded. The log did not identify the backend at that line. Do not infer an actual WebGL renderer failure or success from this exception.

Recovery: fixed-size visible surface and backend identity assertions; SVG viewport screenshot without element actionability/scroll waiting; Canvas/WebGL direct backing-buffer PNG (WebGL finish/error/context checks). Raster nonblank, size and deterministic pixel checks remain mandatory, as do original raw scene parity and context-loss checks. rAF measurement remains independent of readback and is not a physical display guarantee. Record partial diagnostic state and raw samples after every stage to retain evidence if any later step fails. No performance thresholds changed. V5–V7 were skipped in the failed run. Previous failed artifact: https://github.com/fthyco/GRAPHyco/actions/runs/48649082561/artifacts/16457897046.

The recovery must pass CI before acceptance.


---

## VISUAL_MAX_INSTANCED.md

[Original record](https://github.com/fthyco/GRAPHyco/blob/fe917abe43c7437745374ea2d656aa97f9397767/verification/VISUAL_MAX_INSTANCED.md)

### Instanced WebGL2 acceptance evidence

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


---

## VISUAL_MAX_NATIVE_HARNESS.md

[Original record](https://github.com/fthyco/GRAPHyco/blob/fe917abe43c7437745374ea2d656aa97f9397767/verification/VISUAL_MAX_NATIVE_HARNESS.md)

### Native-graphics harness regression — verified CPU/software run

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


---

## VISUAL_MAX_NATIVE_FIRST_TRIAL.md

[Original record](https://github.com/fthyco/GRAPHyco/blob/fe917abe43c7437745374ea2d656aa97f9397767/verification/VISUAL_MAX_NATIVE_FIRST_TRIAL.md)

### Native graphics first desktop trial — incomplete performance acceptance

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

---

## VISUAL_MAX_NATIVE_ACCELERATED.md

[Original record](https://github.com/fthyco/GRAPHyco/blob/fe917abe43c7437745374ea2d656aa97f9397767/verification/VISUAL_MAX_NATIVE_ACCELERATED.md)

### Native accelerated cinematic performance — verified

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


---

## VISUAL_MAX_NATIVE_HARNESS_FINAL.md

[Original record](https://github.com/fthyco/GRAPHyco/blob/fe917abe43c7437745374ea2d656aa97f9397767/verification/VISUAL_MAX_NATIVE_HARNESS_FINAL.md)

### Native harness regression closure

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

