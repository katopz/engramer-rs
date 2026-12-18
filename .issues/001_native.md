# Measure in-process generation
**Status:** In progress
**Claimed:** codex-engr-native, 1797607918, expires 2026-12-20T15:31:58Z

- [ ] Isolate the Candle Metal host under bench/native.
- [ ] Match all corrected IDs in bench/generation.json on every run and require an uncorrected miss.
- [ ] Measure seven rotated rounds after warmup, including synchronization. Compare Metal selection with host readback. Require a median gain of 5% and six paired wins to recommend one. Keep historical Python timings separate.
