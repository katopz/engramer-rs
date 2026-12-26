# Re-measure SQLite updates after the move to write-ahead logging

**Status:** OPEN. Waits for a quiet m3 (load under 6.0). The upstream sync this issue tracked is [done](../.docs/001_runtime.md#storage-and-guarded-updates).

The SQLite update times in the [live comparison](../bench/README.md#live-backend-comparison)
were measured with a rollback journal. The run takes under a minute after
the build. m3 was at load 12.9 on 2026-12-27.

- [ ] On a quiet m3 run `cargo run --locked --release --features disk,turso-refresh --example backend_compare`.
  Replace the table, `bench/backend_compare.txt`, the note above the table and
  the provenance line. Recheck whether Turso still wins the initial update.
