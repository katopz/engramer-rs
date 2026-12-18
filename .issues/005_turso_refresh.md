# Turso snapshot refresh
**Status:** Active. Compare with 394ff30 on the same committed counts.
**Claimed:** codex-5e06023a6297@m3, 1797612509, expires 2026-12-20T16:48:29Z

- [ ] Measure full loads, unchanged refreshes and small committed updates.
- [ ] Remove redundant histogram storage during loading and refit only changed suffixes on refresh.
- [ ] Verify rollback, threshold crossings, removal, unchanged readers, restart, invalid data and fallback against a full snapshot.
- [ ] Record the performance and memory tradeoff and keep opt-in behavior isolated.
