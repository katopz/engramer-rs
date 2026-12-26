# Engramer implementation and measurement record

The core library accepts token IDs. The caller supplies tokenization, embeddings and frozen model execution. See the [boundary contract](../BOUNDARY.md) and [API examples](../README.md).

| Commit | Landed behavior | Evidence |
|---|---|---|
| 0215eca | Uniform and frozen-reference sparse corrections, routing and low-rank fitting | [Research](../.research/001_Engramer.md) |
| 8baee19 | Incremental SQLite transactions, prompt and gate exchange, PEFT packaging and beam-safe generation hooks | [Runtime checks](../.plans/001_runtime.md) |
| 45ea68f | Isolated native Metal host | [Native timing](../bench/native/README.md). Both corrected paths recalled all 12 IDs. Neither cleared the selection gate. |
| 6c0197b | Inline singleton counts, contiguous corrections and parallel fitting by order | [Nine paired rounds](../bench/fit_ab.json). Exact candidate IDs and weight bits on all tested suffixes. |
| 330b091 | x86-64 runtime dispatch in the comparison example | [AVX2 evidence](#avx2-evidence). No production dispatch change. |
| 39232fd | Explicit ownership, dependency scopes and drift ledger | Issue 004 closed after the scoped contract check found zero sibling dependency edges. |

## AVX2 evidence

Issue 003 validation ran on Windows x86-64 at 330b091 with rustc 1.93.0, Intel Core i7-13700K. The precheck and timed run both passed exact comparisons. Each ratio is the median of 15 paired ordinary Rust times divided by corresponding explicit SIMD times. Values above one favor explicit SIMD.

| Elements | Normalized dot | Clamped mass |
|---:|---:|---:|
| 8 | 2.390 | 1.272 |
| 32 | 2.751 | 1.196 |
| 384 | 1.751 | 1.127 |
| 385 | 1.744 | 1.136 |
| 768 | 1.613 | 1.064 |
| 1537 | 1.559 | 1.030 |

The dot product exceeded 1.05 at every required width. The clamped reduction missed at 1,537. Neither has demonstrated an application-level gain on this CPU. Keep both in the [probe](../examples/simd_probe.rs). The microbenchmark decision closes Issue 003. A production change requires a separate workload measurement.

The exclusive run reported 0% processor load, 17,232,416 KiB free and 23,635,148,800 of 79,136,702,464 bytes committed. The largest resident processes by private bytes were the editor (4.62 GB), a training process (3.26 GB), terminal (1.56 GB), WSL (1.47 GB) and antimalware service (0.76 GB). The host report records memory occupancy, not per-process execution time. [Reproduction instructions](../bench/README.md#x86-64-validation).

## Disk reader

Commit `689cade` borrows SQLite blobs and skips impossible suffixes. See the
[paired lookup measurements](../bench/README.md#sqlite-lookup-latency)
and [Turso SQL probes](../bench/README.md#turso-compatibility).

## Turso snapshots and parallel scoring

Commit `1586bdd` adds a separate native rowid store and parallel batch scoring. Each update commits counts. Readers choose when to replace a frozen snapshot. [Measurements](../bench/README.md#parallel-scoring-from-a-turso-snapshot) cover warmed scoring with a resident four-worker pool. Loading the snapshot still requires copying and allocation.

## Incremental Turso refresh

Commit `a37f16b` resolves issue 005. Enable `turso-refresh` for a
single writer with frequent small updates. Unchanged refreshes reuse
the published snapshot. Affected shards are replaced only after all
reads and fits succeed. Rollback, threshold changes, fallback, invalid
suffixes, restart, tensor export and reader isolation are covered by
[store tests](../tests/turso_store.rs). The [paired benchmark](../bench/README.md#turso-refresh)
shows faster rebuilds and a lookup penalty. Full snapshots remain available.

## Storage selection

Commit `2b77152` resolves issue 006. The [live comparison](../bench/README.md#live-backend-comparison)
keeps the in-memory default and selects Turso refresh as the recommended
path for new persistent stores with a single writer and a RAM-resident index.
The SQLite API and on-disk compatibility remain unchanged.

## Short suffix lookup

Commit `7bdb251` resolves issue 007. The opt-in `turso-short` index
reuses correction slices and falls back to exact hashing for ambiguous
slots. The [measurements](../bench/README.md#short-turso-suffixes) support
read-heavy use on short, low-ambiguity histories. The initial load and
isolated update results favor keeping the RAM default.

## Held-out token evaluation

Issue 008 closed with fixture support in `9795254` and adaptive shard
indexes in `ef82d2a`. The [corpus comparison](../bench/README.md#held-out-token-lookup)
supersedes the synthetic result for default selection. Keep RAM as default
and use `turso-short` selectively for persistent short-context reads.

## Dialogue evaluation

Commit `8fb9172` closes issue 009. Multi-document fixtures preserve
conversation boundaries. The [MultiWOZ results](../bench/README.md#held-out-dialogue)
support the short index for repeated reads of persistent snapshots.
RAM retains the default for mixed writes and reads.

## Repeated reads in RAM

Commit `586f160` resolves issue 010. RAM snapshots and Turso shards
share the same exact short-key index. The [paired comparison](../bench/README.md#short-index-for-ram-snapshots)
keeps RAM preparation explicit because a single documentation batch
did not recover its construction cost. The Cargo default remains unchanged.

## RAM index construction

Commit `261dcd7` closes issue 011. Both index builders validate widths during insertion. The [first-use comparison](../bench/README.md#first-use-of-the-ram-index) retains explicit preparation and linear probing.

## Compact short-index offsets

Commit `59da9f8` closes issue 012. The [comparison](../bench/README.md#compact-offsets)
keeps compact offsets opt-in. Exact range tests cover 65,535, 65,536 and
65,537 corrections. The counter uses typed slice references. The automatic
dereference rewrite that miscounted boxed slices was corrected in
riir-refine `266a8d37`.

## Count floor

Commit `dd598bb` adds `Memory::fit_with`, which takes a minimum transition
count. The [per-suite example](../examples/fit_suite.rs) fits one
exact-row table per order.

## Upstream ver.0.03

Commit `b5c1652` moves the port to upstream `dbb9cd1`. It adds the
`semantic` module (scoped routing, hard-negative mining, a ridge
projection and calibrated gates) and `Processor::continuation` for
guarded multi-token answers. The caller supplies embeddings through
`TextEncoder`. The module builds with default features. Saving indexes
needs `tensors`. The [module header](../src/semantic.rs) lists the
differences from upstream, including partial NFKC folding and
safetensors bytes that differ from Python's.

The [semantic](../tests/semantic.rs), [projection](../tests/projection.rs)
and [continuation](../tests/continuation.rs) suites replay the upstream
scenarios against Python goldens. The README records the
[mechanism costs](../README.md#whats-new-in-the-ver003-port).

## Generation at ver.0.03

Commit `9be2e00` closes issue 013. [Python and piped Rust](../bench/generation.md)
stay tied, at 91.36 and 92.58 ms for 12 tokens. On the
[native host](../bench/native/README.md) Metal selection won four of seven
rounds and again missed the selection gate. Both corrected paths recalled
all 12 tokens in every round.

## Fixes from upstream after ver.0.03

Commit `465440e`, checked 2026-12-27 against upstream `6676ecf`. Five defects it fixed were
also in this port. [Regression tests](../tests/upstream_fixes.rs) use
weights derived from the KKT conditions.

- The residual solver took its search range from the smallest logit, so a
  column masked with `f32::MIN` gave wrong corrections. Unobserved columns
  now count only through their combined mass, and `-inf` masks are accepted.
- `Online::with_reference` accepts model outputs padded past the vocabulary
  and counts the padded probability.
- Fitting rejects penalties below 1e-12. Older stored memories still load.
- "No. 42" and "No: 42" no longer set the negation feature.
- Safetensors loading rejects duplicate and zero corrections.

The old and new solvers were compared on 60,000 random references. 59,596
gave identical weight bits. The other 404 had at most six tokens, and their
corrected probabilities agreed within 3e-7. When every token is observed
and pinned at a bound, a constant can be added to all the weights without
changing the probabilities.

## Storage and guarded updates

Commit `f6a1b6f` moves the pin to upstream `6676ecf`. All four
[compatibility checks](../README.md#verify) pass against it.

- The online database uses write-ahead logging. Before, a reader holding a
  transaction open made the writer's commit fail with a busy error.
- `save_ssd` refuses to replace a database, which used to destroy its counts.
  This is a breaking change. No sibling repository calls it.
- Creating or exporting refuses leftover SQLite sidecar files. Apple's SQLite
  keeps an empty `-wal` file and a `-shm` file after closing.
- The [guarded settings](../src/guarded.rs) work with every store. Upstream
  puts them on its SQLite class. Its document-batched update needs no
  counterpart here, since callers can loop over `docs.chunks(n)`.

The [storage tests](../tests/live.rs) cover each case.
