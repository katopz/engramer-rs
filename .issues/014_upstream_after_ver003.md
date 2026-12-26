# Upstream changes after ver.0.03

**Status:** IN PROGRESS. The correctness fixes landed in `465440e`; the storage and new-feature changes below remain.
**Claimed:** engramer-rs-74@m3, 1798310964, expires 2026-12-28T18:49:24Z

Upstream moved from the pin `dbb9cd1` to `6676ecf` (checked 2026-12-27). What
is already ported is in [the runtime record](../.docs/001_runtime.md#fixes-from-upstream-after-ver003).

- [ ] T1 Storage. Upstream's online database now requires WAL mode with a 30 s
  busy timeout. Creating a database refuses leftover `-wal`, `-shm` and
  `-journal` files, and `save_ssd` refuses to replace an existing file. Here
  `Memory::save_ssd` still renames over the target, which would destroy an
  online database's counts and could pair a new file with an old WAL. Refusing
  to replace is a breaking API change, so check callers first. Test a reader
  held open during an update, and exchange files with Python in both directions
  (`bench/exchange.py`).
- [ ] T2 Guarded online updates: `create_guarded` (orders 4 to 5, minimum count
  2, strength at most 0.3), `update_verified` and `update_batched`. Upstream
  measured sampling collapse when a model's own output is fed back.
- [ ] T3 Decide whether `LogisticHead` and `BytePredictor` belong here. They
  train a predictor by gradient descent, which the boundary contract does not
  list. Record the decision either way.
- [ ] T4 Move the pin to the checked commit and rerun the compatibility checks
  in the README's Verify section.
