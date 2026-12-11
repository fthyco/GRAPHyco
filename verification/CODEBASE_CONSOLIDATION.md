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
