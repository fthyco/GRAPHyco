# GRAPHyco — MLOSS manuscript evidence outline

Proposed title: GRAPHyco: Structural and Functional Analysis of Neural Networks in PyTorch

1. Motivation: architecture-level symbolic topology and runtime gradient/activation analysis within one workflow.
2. Software design: FX dependencies versus explicitly marked containment; exact directed graph metrics versus legacy proxies; bounded runtime telemetry and export; MIT, installation and reproducibility.
3. Evidence: independent NetworkX oracle (4,406 cases, zero violations); degree-matched graph discrimination; six torchvision symbolic extraction checks; exploratory trained-model intervention results (synthetic Phase 3A shows functional measures outperform structural-only in that setup); matched composite benchmark (static lower latency, joint higher latency); TorchLens RMS parity at 12 boundaries; 202 CPU tests, coverage 96.29% line/91.51% branch, optional CPU optimization, long-run memory guard. Add final campaign results only after verified completion.
4. Related tools, practical use cases, and limitations. CPU-only validation, non-equivalent graph granularities, no universal causal importance claims, monitoring cost, actual independent adoption pending. Do not infer user-effort reductions from code size. 
5. Availability and citation. Exact reviewed version/tag, permanent evidence, repository and reproducible instructions, honest maintenance/feedback status.

Up to four JMLR-format pages plus references. This is a writing outline, not a submission-ready paper. Cover letter must identify MLOSS submission and describe the reviewed release and actual evidence. No fabricated independent users or publication status.
