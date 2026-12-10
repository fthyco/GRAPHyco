# V0 acceptance record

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
