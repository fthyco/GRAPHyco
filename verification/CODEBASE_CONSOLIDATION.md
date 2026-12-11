# Internal codebase consolidation

Baseline: [verified repository cleanup candidate](https://github.com/fthyco/GRAPHyco/tree/5ba0826aa31d83105c3d2c97d33e309eafebf827). All 28 source/static files from the previously built source archive were independently matched by Git blob hashes to this revision before inspection.

## Scope and changes

| Area | Change |
|---|---|
| Execution bridge | Share exact FX/module observer initialization, fallback provenance, static metric setup between DynamicExecutionBridge and LiveTrainingMonitor. Preserve lifecycle differences. |
| Query | One directed neighbor/sibling implementation, existing sorting and legacy key behavior. |
| Renderer | Single ordered list of inlined JS assets, retaining script order and safe JSON encoding. |
| Browser export | SVG download uses the existing shared download helper. |
| Imports | Remove unused TYPE_CHECKING-only NodeIdentityRegistry import; preserve public re-exports. |

Production files: 28 before and after, five modified; 6575 -> 6542 physical source lines (including comments and blanks). No public feature, API signature, scientific formula, layout, styling, package dependency, or existing test removed. The initial repository cleanup remains separate.

## Review method and limits

AST-based import/reference and repeated statement-block screening of Python, JavaScript function-reference and duplicate-line screening, manual inspection of shared initialization, query and renderer paths. All mandatory dependencies (torch, numpy, scipy) have direct uses; pandas and PySide6 retain optional query and GUI uses. Public exports, dynamic callbacks, compatibility adapters and independent reference implementations are not dead code merely because direct references are sparse. No deletion of public APIs. The repeated report construction and other context-dependent logic remain candidates for later review; no proof that every possible duplication or unreachable branch has been eliminated. No generic rewrite or blanket lint formatting.

## Local evidence

- Exact source blob matches before and after changes; Node syntax check and Python compile passed.
- 101 focused tests passed (96 existing tests plus 5 new cases) locally on Python 3.13, PyTorch 2.10.0 CPU. Includes query, renderer/security, runtime contracts, gradient monitoring, policy integration and measured flow.
- New tests exercise 20 seeded directed graphs (including self-loops, missing nodes and ignored legacy keys), trace/module/fallback and strict trace behavior, ordered self-contained asset assembly.
- Original full closure gates and package matrix are retained, with exact authorized source blob allowlist and original test preservation. New full CI result is pending; previous native Radeon result is not a remeasurement of this candidate. Browser performance and raster diagnostics remain scoped.

## Second consolidation — shared observation and report assembly

First-round full acceptance verified at [b0779ed](https://github.com/fthyco/GRAPHyco/commit/b0779ed91b214ff479ecc2c84e89867630471b69): [visual acceptance](https://github.com/fthyco/GRAPHyco/actions/runs/48770105152) 283 passed, 3 skipped; [package matrix](https://github.com/fthyco/GRAPHyco/actions/runs/48770105213) all six jobs succeeded. The software frame-clock target still failed for active backends; this is not physical GPU evidence.

- Shared snapshot capture and history retention in the execution bridge and live monitor; preserve caller-specific step and latest-state updates, optimizer ordering, gradient restoration, hook lifecycle and exception paths.
- Shared JSON report construction for bridge and live observations, with explicit graph and static evaluation inputs. No change to schema, summary formulas, or trajectory encoding.
- Seven additional regression cases: six combinations of FX/module and history bound 1/2/unbounded, plus identical-observation report equality and exact serialized bytes.
- Net production source change in this round: -36 physical lines. Existing public APIs, prior tests, metrics, package metadata, renderer and visual design preserved. The first-round local tests do not cover this round. Await full exact-revision CI before acceptance.

## Second-round acceptance and default-branch promotion

The exact consolidated source revision [ff7ce8b](https://github.com/fthyco/GRAPHyco/commit/ff7ce8bb5b3d9ab2a7ca7eff70854b2a81f0cb1e) passed [unified acceptance](https://github.com/fthyco/GRAPHyco/actions/runs/48778317593): 290 passed, 3 CUDA skips, no failures; [package foundation](https://github.com/fthyco/GRAPHyco/actions/runs/48778317828): all six jobs passed. Evidence artifact [16518189902](https://github.com/fthyco/GRAPHyco/actions/runs/48778317593/artifacts/16518189902), SHA256 `3f6a94b464a2ae9c4d7314d21028e4d05c6ba8bc98686877277f6c9c07ff01d2`, expires 2027-03-11. Software frame-clock target remained unmet; prior native Radeon evidence is configuration-specific. No new training or physical GPU certification is claimed. The approved default-branch promotion preserves all production/test blobs, package version and history, and reroutes the two acceptance workflows to main. Branch retirement is deferred until verification on main. No release publication is authorized.
