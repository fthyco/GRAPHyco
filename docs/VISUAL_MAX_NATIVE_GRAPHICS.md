# Native graphics benchmark

Use the exact exported DenseNet121 report from the verified run (artifact 16463191356; path ends in P5/densenet.html), not a newly chosen scene. Obtain the archive from https://github.com/fthyco/GRAPHyco/actions/runs/48656583381/artifacts/16463191356 and extract it. On a desktop with a working graphics driver, checkout visual-max at the commit containing this guide and install the browser harness:

```sh
python -m pip install playwright==1.65.3 Pillow
python -m playwright install chromium
python demo/verify_visual_max_raster.py /path/to/P5/densenet.html output/native-raster --hardware --headed --repeats 3
```

Use a display with enough space for the 1920x1080 viewport, close other heavy graphics workloads, and record the actual GPU/driver/display refresh (e.g. `lspci -k` and desktop display settings). Do not force SwiftShader, or silently switch to software. The script records renderer identity, browser version, report hash, every timing trial, nonblank raster checks, semantic checks, and partial evidence; it rejects known software renderer strings. If headed playback is unavailable, --hardware without --headed can test native headless rendering, but label the scope correctly. Do not claim physical presentation FPS from rAF alone. A failed timing target remains an explicit result in raster.json, not a successful performance certification. Preserve output/native-raster and include hardware details when sharing evidence. Existing CI default remains software-only and unchanged in test semantics.
