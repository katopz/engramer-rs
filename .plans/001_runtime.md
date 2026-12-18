# Runtime integration
**Status:** Complete on develop
**Lease closed:** codex-engramer, 1797607557, expires 2026-12-20T15:25:57Z

- [x] Reuse the in-memory counter and solver for transactional SQLite updates. Verify rollback, existing readers and Python exchange.
- [x] Exchange Python prompt indexes and confidence gates with identity checks.
- [x] Package low-rank factors as PEFT adapters and check the output projection.
- [x] Connect scoring to generation and test first-step routing and beam reordering.
- [x] Compare generated token IDs and end-to-end time against Python on a frozen GPU model. Report transfer costs separately from the core benchmark.

## Evidence

The all-feature suite passed 16 checks including the README example. Default features passed eight. Formatting and strict Clippy passed. The SQLite trigger test forces a metadata failure after row changes and confirms rollback. The generation tests check reordered beams, abstention and score dimensions.

Python ran bench/exchange.py and bench/prompts.py against Engramer 5fa9ef421521936881c7a5ce3aa2789ae7b97ec2. Both directions passed. bench/peft.py loaded the Rust files into a small offline GPT-2 and verified token IDs 8 and 9, untouched columns and restoration.

[Generation measurements](../bench/generation.md) include the Rust pipe overhead. The standalone lookup benchmark excludes transport. The seven-pair MPS result is effectively tied on one familiar prompt. No general quality or decoding speed claim. Generic reviewer agreed in both rounds.
