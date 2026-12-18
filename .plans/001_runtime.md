# Runtime integration
**Status:** In progress on develop
**Claimed:** codex-engramer, 1797607557, expires 2026-12-20T15:25:57Z

- [ ] Reuse the in-memory counter and solver for transactional SQLite updates. Verify rollback, existing readers and Python exchange.
- [ ] Exchange Python prompt indexes and confidence gates with identity checks.
- [ ] Package low-rank factors as PEFT adapters and check the output projection.
- [ ] Connect scoring to generation and test first-step routing and beam reordering.
- [ ] Compare generated token IDs and end-to-end time against Python on a frozen GPU model. Report transfer costs separately from the core benchmark.
