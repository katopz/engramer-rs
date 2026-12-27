# Generalization: recall transfer and foil flips on unseen wording

**Status:** OPEN.
**Claimed:** Engramer-rs-014@m3, 1798343672, expires 2026-12-29T04:00:00Z

The research note's stated weakest point (katgpt-rs Research 716): "One
familiar continuation tests recall on one prompt. It cannot settle the
paper's near-miss problem. The decisive comparison would match recall while
reducing foil flips on unseen wording."

The port has measured fit/lookup speed, storage lanes, SQLite allocations
and native generation (no acceleration demonstrated, bench/native). It has
not measured behaviour on wording the memory was not fitted on:

- **recall transfer** - the same question re-worded so the decisive suffix
  is intact behind novel filler: does the correction still fire?
- **near-miss foils** - probes that share a trained suffix with a different
  question and a different expected token (the paper's "same suffix, other
  question" failure): fire rate and flip rate, on repeated decisive windows
  and on singleton noise windows.
- **the decline floor** - all-novel probes must decline (empty row); and
  the `fit_with` count floor's trade against the foil surface: it can only
  remove flips from windows whose observation count sits below the floor.

Cell: deterministic synthetic fixture (seeded splitmix64, 64 questions,
repeated main tails + singleton noise tails per question), grid over
(repeats K, min_count), std-only example `examples/generalization.rs`
writing `bench/generalization.json`. Accuracy cell - no timing claims.
