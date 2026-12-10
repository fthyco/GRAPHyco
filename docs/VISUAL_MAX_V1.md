# V1 visual grammar — candidate

Retain the accepted paper/ink and dark inverse, fine rounded lines, bounded node radius, selected-node halo, recorded sweep and continuous measured overlays. Reduce hover stroke to avoid a hard outline. No new artistic data.

Display scales: robust q98 (default) and fixed full max, both using the positive absolute eligible series q10 as soft-log knee and exponent 1.45. Quantile convention is lower order statistic floor((n-1)*q). Empty series uses cap=0/k=1; zero and unavailable have no measured overlay. Values above cap saturate only visually; disclose the number and fraction of positive series observations above the cap and the actual maximum. Full max has zero above-cap observations. Raw values are unchanged. Delta scope requires comparable observations; nonfinite difference is unavailable. Incident node emphasis is a bounded visual cue. In live injection a new series clears existing domains; no native live edge capture is advertised.

V1 candidate acceptance adds exact independent quantile/count checks, extreme/zero/singleton fixtures, monotonic encoding, preserved raw values and geometry across scale switches, and real measured contrast distributions. The previous P0–P5 gates remain mandatory. Aesthetic approval and broader dense visual review are still required before calling V1 complete. No WebGL or training work in this commit.
