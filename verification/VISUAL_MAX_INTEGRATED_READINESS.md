# Visual Max integrated readiness — verified run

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
