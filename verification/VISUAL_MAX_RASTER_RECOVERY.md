# V4 raster diagnostic recovery

Run 48649082561 (candidate 9558308e32d01c7e82f5f59f8443890bcd555df6) failed in demo/verify_visual_max_raster.py line 45 with Playwright Locator.screenshot timeout while waiting for element stability, after P0–P5 and the existing SVG/Canvas motion test succeeded. The log did not identify the backend at that line. Do not infer an actual WebGL renderer failure or success from this exception.

Recovery: fixed-size visible surface and backend identity assertions; SVG viewport screenshot without element actionability/scroll waiting; Canvas/WebGL direct backing-buffer PNG (WebGL finish/error/context checks). Raster nonblank, size and deterministic pixel checks remain mandatory, as do original raw scene parity and context-loss checks. rAF measurement remains independent of readback and is not a physical display guarantee. Record partial diagnostic state and raw samples after every stage to retain evidence if any later step fails. No performance thresholds changed. V5–V7 were skipped in the failed run. Previous failed artifact: https://github.com/fthyco/GRAPHyco/actions/runs/48649082561/artifacts/16457897046.

The recovery must pass CI before acceptance.
