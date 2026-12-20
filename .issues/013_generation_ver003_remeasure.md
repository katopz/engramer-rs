# Generation cells re-measure at ver.0.03 (m3)

**Status:** Complete

**Lease closed:** zed-d8a06f59@m3, 1797750463, expires 2026-12-22T07:07Z

The README marked the end-to-end generation and native Metal rows ver.0.02-era
("annotated, not re-measured") — the SmolLM2 checkpoint was gone from the
machine at the ver.0.03 re-sync. This lane re-measured both cells at the
ver.0.03 pin (dbb9cd1) on m3 and landed the rows + charts in the same commit.
The predeclared native rule (5% lower median + ≥6 paired wins, or stays a
benchmark choice) is unchanged; no promotion claim rides this lane.

- [x] Clone upstream at pin dbb9cd1 into .raw/Engramer
- [x] Download + verify SmolLM2-135M @ 93efa2f (prepare_native.py SHA256 gate, /tmp/engramer-smollm-v3)
- [x] Build release `generate` example + bench/native crate
- [x] Quiet-box gate: bench_preflight PROVENANCE (generation run load=5.46, native run load=4.22, ceiling 6.0)
- [x] generation.py --smoke (parity stats + recall), then the timed 7-pair run
- [x] bench/native 7-round run (base/host/Metal rotation, fixture cross-check)
- [x] Regenerate charts; update bench/generation.md, generation.json, native/results.json, native/README.md, README.md rows (ver.0.02-era annotation removed)
- [x] Commit + push; fold the lease on close; rm the .raw clone + /tmp checkpoint at completion

## Results (2026-12-20, Apple M3 Max, AC, High Power)

- End-to-end MPS, 12 greedy tokens, median of 7 alternating pairs:
  Python 91.36 ms, Rust via IPC 92.58 ms — median difference 1.3%, the same
  "effectively tied" read as the ver.0.02 record (94.53 / 94.01, under 1%).
- Native Metal, median of 7 rotated rounds: base 43.83 ms, host 44.84 ms,
  Metal 44.29 ms — Metal 1.2% lower, 4/7 paired wins, the same 4/7 as the
  ver.0.02 record. Neither path qualifies; both remain benchmark choices.
- Both corrected arms reproduced all 12 reference tokens on every round at
  ver.0.03 (scope-aware routing, calibrated gates, guarded continuations);
  the uncorrected base diverged identically to the old record.
