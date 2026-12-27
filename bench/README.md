# Comparing CPU suffix memory

From the crate root, point PYTHONPATH at the source tree of
[Engramer at dbb9cd1](https://github.com/Summer110622/Engramer/tree/dbb9cd1af74257a93d5482c61569f0541585cce2).
Use your CPU name as the last argument.

```sh
export PYTHONPATH=/absolute/path/to/Engramer/src
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
cargo build --release --example measure
uv run --no-project --with numpy==2.4.6 --with safetensors --with huggingface-hub python bench/compare.py 'Apple M3 Max'
```

Use `--render` in place of the CPU name to regenerate both SVGs from results.json.

Python generates all inputs once with seed 42. The 256 independent documents
each contain 128 IDs, alternating between uniform draws over 512 and 32 IDs.
Both arms fit orders 2 through 5 with vocabulary 512, penalty 0.05 and minimum
count 1. Of 32,768 queries, three quarters come from five-token windows
before observed continuations. The rest use five repetitions of ID 511.
This synthetic mix favors exact hits and misses. It cannot predict production
performance on a different suffix distribution.

One warmup pair precedes seven alternating-order pairs. Each Rust invocation
uses a fresh process. Timers exclude startup, input parsing, validation of
results and serialization. Fit includes model construction. Lookup sums
the returned row lengths using each library's public API. Python materializes
a dictionary and Rust borrows a slice, so the ratio includes allocation and
conversion costs. Every round checks context and coefficient counts, total
returned entries, and every query's candidate IDs and weights (absolute
tolerance 1e-6 after Rust's decimal formatting). Raw samples are seconds.
No encoder, tokenization, generation or GPU work enters either timer.

Measured on Apple M3 Max with 33 of 64 GB free, no heavy contenders at
launch, CPU utilization 19%. Commit limit unavailable.

```text
PROVENANCE: power=AC Power load=3.22 swap=500.19M canary=skipped powermode=2(high) ane=ok
```

Rust used four fit workers on this fixture, one per suffix length, and one lookup thread. Python used the single-thread settings above.

## Rust optimization

[Raw measurements](fit_ab.json) compare four cumulative builds on the same inputs in nine rotated rounds following one warmup per build. The timers exclude exact output. Every invocation emits decimal f32 bit patterns for 32,768 queries and all 127,488 training suffix occurrences. The driver rejects a difference in the byte stream, counts or row cardinality. The [gate](https://github.com/katopz/engramer-rs/blob/fbec897/.issues/002_fit.md) required at least 5% lower median fit time and at most 5% lookup regression with exact parity.

| Build | Fit ms | Lookup ms |
|---|---:|---:|
| a433268 | 35.60 | 2.44 |
| Inline singletons, shared weight and scratch reuse | 16.88 | 1.81 |
| Compact serial, including owned key transfer and capacity reservation | 12.21 | 1.23 |
| Compact parallel, four workers | 3.21 | 1.24 |

The default beat the baseline in every round on both timers. Compact serial and parallel lookup were close. The parallel speedup includes splitting the index by suffix order, so it cannot be attributed solely to threads. The thresholds limit thread creation and are engineering choices. The fixture contains 103,960 single-target contexts among 108,365 total. Other corpus distributions can yield different results. Claude independently reviewed the promotion and agreed.

Reproduce the baseline, serial and default comparison from the repository root. The singletons-only row was an intermediate experiment. The baseline uses its original library with the same instrument as the current builds.

```sh
set -eu
work=$(mktemp -d)
git archive a433268 | tar -x -C "$work"
cp examples/measure.rs "$work/examples/"
cargo build --release --example measure --manifest-path "$work/Cargo.toml" --target-dir "$work/base"
cargo build --release --example measure --no-default-features --target-dir "$work/serial"
cargo build --release --example measure --target-dir "$work/current"
uv run --no-project python bench/fit_ab.py base="$work/base/release/examples/measure" compact="$work/serial/release/examples/measure" parallel="$work/current/release/examples/measure"
```

Apple M3 Max, 34 of 64 GB free, CPU 22%, no heavy contenders reported, commit limit unavailable. The earlier run with a busy editor was discarded.

```text
PROVENANCE: power=AC Power load=3.39 swap=500.19M canary=skipped powermode=2(high) ane=ok
```

## SIMD decision

`cargo run --release --example simd_probe` compares explicit AArch64 NEON with ordinary optimized Rust. Both retain the same scalar reduction order. Each ratio is the median of 15 alternating pairs after warmup. Above one favors explicit NEON.

| Elements | Normalized dot | Clamped mass |
|---:|---:|---:|
| 8 | 1.346 | 1.819 |
| 32 | 1.016 | 1.661 |
| 384 | 0.979 | 0.919 |
| 385 | 0.992 | 0.915 |
| 768 | 0.983 | 0.820 |
| 1537 | 0.989 | 0.776 |

Explicit NEON lost at every tested size from 384 upward. The fit fixture never entered the fallback bisection that uses the clamped mass loop. The short-vector wins therefore establish no gain for this workload. The probe stays isolated from the library. [AVX2 results](../.docs/001_runtime.md#avx2-evidence) are reported separately.

Apple M3 Max, 34 of 64 GB free, CPU 25%, no heavy contenders reported, commit limit unavailable.

```text
PROVENANCE: power=AC Power load=4.09 swap=500.19M canary=skipped powermode=2(high) ane=warm
```

Optimization 6c0197b closed the sparse fit comparison after exact parity and release validation.

### x86-64 validation

The same example selects AVX2 at runtime on x86-64 and refuses unsupported CPUs. Use a generic release build so the reference stays independent of the specialized target feature. The vector paths divide and multiply eight f32 lanes or clamp four f64 lanes at once, then sum in input order. These kernels live only in the example.

```sh
cargo run --release --example simd_probe -- --check-only
cargo run --release --example simd_probe
```

On a quiet Windows x64 host, `./bench/avx2.ps1 -Report results.json` runs the standalone probe, checks parity before timing and saves the machine context and all 12 comparisons. The gate requires matching bits and a median paired ratio above 1.05 for each measured width of 384 or more. A production change also requires a measured workload gain.

## SQLite lookup allocations

On the M3 Max, the Rust allocator counted these calls and requested bytes
per warmed `SsdMemory::lookup`. Debug and release agreed. The baseline
was `3bf2015` with the mechanical `is_multiple_of` validation cleanup.
SQLite's own allocator and page cache are outside the counter.

| Query | Before calls / bytes | After calls / bytes |
|---|---:|---:|
| [1,2,3,4,5] | 5 / 1108 | 2 / 576 |
| [9,9,9,9,5] | 5 / 1108 | 2 / 576 |
| [9,9,9,9,9] | 2 / 84 | 1 / 64 |
| [999,999,999,999,999] | 2 / 84 | 0 / 0 |
| [1,2] | 5 / 88 | 2 / 72 |

Fit 64 documents `[1,2,3,4,5,t]` for t from 1 through 64 with vocabulary
128, orders 1 through 5 and penalty 0.001. Save and reopen one static
database. In a single-threaded binary with the disk feature, wrap the
System allocator and count alloc calls and layout sizes. For each query,
compare 128 warmups with the in-memory row, reset both counters, then
consume 10,000 results through black_box. Divide totals by 10,000.

Short keys use up to 64 stack bytes. Both result blobs are decoded before
advancing the cursor, saving two 256-byte copies on a 64-candidate hit.
A key longer than 16 IDs still uses a vector. These counts establish
allocation savings only. The timing preflight refused a latency verdict.

## SQLite lookup latency

[Raw pairs](disk_lookup.txt) · [Rust harness](disk_lookup.rs) · [Allocation counts](#sqlite-lookup-allocations)

The allocation reduction had a small effect on elapsed time. For valid inputs,
the median paired advantage ranged from 0.4% to 1.1%. Treat this as a local
observation. The invalid query returns before opening a transaction, so it
measures input rejection and is excluded from that range.

| Query | 3bf2015 ns | 689cade ns | Faster pairs for 689cade |
|---|---:|---:|---:|
| 64 candidates | 4402.38 | 4367.55 | 15/16 |
| Backoff to order one | 5399.57 | 5360.36 | 13/16 |
| Valid miss | 5143.03 | 5096.47 | 14/16 |
| Invalid IDs | 535.58 | 3.24 | 16/16 |
| One candidate | 4305.35 | 4291.02 | 11/16 |

The release binary links both revisions with rusqlite 0.32.1. Two independent
readers share one static file containing 15 rows and 330 coefficients. Each
reader must agree with the in-memory result over 128 warmups per query. Each
pair alternates which reader runs first. Each arm times 10,000 public lookups
including transaction and returned vector disposal. The table reports medians
of per-call batch averages. Ratios in the log are medians of paired ratios
before rounding. This small warm fixture excludes cold storage, concurrent
writers and model execution.

Apple M3 Max, 16 cores, 31 GiB free of 64 GiB at launch. No heavy contenders
reported. Swap capacity was 2 GiB. The preflight passed with the optional
compute canary skipped.

```text
PROVENANCE: power=AC Power load=4.36 swap=476.19M canary=skipped powermode=2(high) ane=ok
```

To reproduce from the repository root with both commits available locally,
run the following in Bash. The harness is isolated from the shipping crate.
Use a quiet machine and let the build finish before taking timings.

```bash
set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work"/{base,trial,ab/src}
git archive 3bf2015 | tar -x -C "$work/base"
git archive 689cade | tar -x -C "$work/trial"
sed 's/^name="engramer"/name="baseline"/' "$work/base/Cargo.toml" > "$work/base/renamed"
mv "$work/base/renamed" "$work/base/Cargo.toml"
cp bench/disk_lookup.rs "$work/ab/src/main.rs"
cp "$work/base/Cargo.lock" "$work/ab/Cargo.lock"
cat > "$work/ab/Cargo.toml" <<'TOML'
[package]
name="disk-ab"
version="0.1.0"
edition="2024"
[dependencies]
baseline={path="../base",features=["disk"]}
engramer={path="../trial",features=["disk"]}
TOML
export CARGO_TARGET_DIR="$work/target"
cargo build --manifest-path "$work/ab/Cargo.toml" --release
"$work/target/release/disk-ab" "$work/fixture"
```

## Turso compatibility

We tested [turso 0.8.4](https://docs.rs/turso/0.8.4/turso/) locally with
default Cargo features disabled and a single-threaded Tokio runtime.
The compatibility question is whether the existing SQLite file and update
protocol work unchanged. This is separate from the SQLite latency comparison.

| Probe | Result |
|---|---|
| Create the two tables from [disk.rs](../src/disk.rs) with the default builder | Both definitions require experimental support for `WITHOUT ROWID`. |
| Enable `Builder::experimental_without_rowid(true)` | Both definitions and a plain insert succeeded. |
| Read a disposable copy of the SQLite fixture with that option | All 15 keys returned byte-identical token and weight blobs. A missing key returned no row. |
| Upsert a count on the composite key | The conflict target failed to resolve. |
| Delete a correction with `RETURNING length(tokens)/4` | The engine rejected deletion from a `WITHOUT ROWID` table. |
| Repeat both writes on ordinary rowid tables in a new database | Two upserts produced count 2. The delete returned 1 for a single coefficient. |

Keep rusqlite for the disk feature. A rowid migration would need to preserve
non-null keys explicitly, handle existing snapshots and pass rollback,
concurrent reader and reopen tests. The successful rowid probe establishes
only two SQL operations. Recheck the [Turso compatibility matrix](https://github.com/tursodatabase/turso/blob/main/COMPAT.md)
and rerun those probes before comparing engine performance.

## Parallel scoring from a Turso snapshot

[Raw pairs](turso_batch.txt) · [Harness](../examples/turso_batch.rs) · [Store](../src/turso_store.rs)

The optional `turso` backend uses a separate rowid database. Its frozen
snapshot feeds the same serial and parallel score processor. These numbers
compare two CPU scoring paths over that snapshot. They say nothing about
database throughput or end-to-end model generation.

| Score rows | Serial µs | Adaptive µs | Median paired speedup | Adaptive wins |
|---:|---:|---:|---:|---:|
| 8 | 0.509 | 0.511 | 0.998× | 7/16 |
| 128 | 9.138 | 9.178 | 1.014× | 9/16 |
| 1,024 | 76.773 | 24.423 | 3.083× | 16/16 |
| 4,096 | 306.120 | 89.880 | 3.396× | 16/16 |

The adaptive path uses the serial loop below 1,024 rows. A preliminary
unconditional four-worker run lost at 8 and 128 rows. We chose the smallest
tested winning batch size as the cutoff. The exact crossover depends on
the machine, stride, hit rate and number of corrections.

Run on a quiet host from the project root with the committed lockfile.

```sh
cargo build --locked --release --all-features --example turso_batch
target/release/examples/turso_batch
```

The example creates, updates and reopens a Turso 0.8.4 store. It loads a
snapshot with 15 suffixes and 330 coefficients, then closes and deletes its
temporary database before timing. Each group of four rows uses two exact
hits, one backoff and one miss. Each hit touches 64 of 128 scores.
The snapshot, prefixes, score buffers and four-worker Rayon pool are reused.

Both arms run inside one pool installation. After 128 warmups per arm,
16 pairs alternate order. Each batch size uses at least 16 calls per arm
per pair and at least 10,000 prefixes per arm per pair. The table reports
median time per batch and the median of paired ratios. Scores must match
bit for bit and have a nonzero effect. A process-wide Rust allocator
counter must remain at zero during each arm's measured work. The test in
[tests/turso_store.rs](../tests/turso_store.rs) separately checks correction
slice identity across workers, caller buffer identity and score parity.

The counter excludes database reads, snapshot construction, initialization
and non-Rust allocations. Calling into Rayon from outside the pool on every
step can allocate scheduler state. Keep the outer CPU scoring loop on the
pool for the measured behavior.

Apple M3 Max, 16 cores, AC, 31 GiB free of 64 GiB, 2 GiB swap capacity,
no heavy contenders. The optional compute canary was skipped.

```text
PROVENANCE: power=AC Power load=3.59 swap=476.19M canary=skipped powermode=2(high) ane=ok
```

## Turso refresh

[Raw pairs](turso_refresh.txt) · [Harness](../examples/turso_refresh.rs)

```sh
cargo run --locked --release --features turso-refresh --example turso_refresh
```

One current-thread runtime alternates the order of `snapshot()` and
`refresh()` on the same committed data. Each mode discards two warmups,
then measures 16 pairs. The database is warm. Load invalidates the cached
index before each pair. Delta commits one four-token document affecting
six suffixes before each pair. Write time is excluded. The harness compares
all 12,282 suffixes, verifies pointer reuse, times 10,000 unchanged refreshes
and probes 16,384 three-token prefixes per arm. Raw columns are full build,
refresh, cached refresh, full lookup and sharded lookup in nanoseconds.
Ratios are medians of paired ratios.

| Mode | Full | Refresh | Paired gain | Refresh wins | Cached | Full lookup | Sharded lookup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Load | 2.866 ms | 2.609 ms | 1.10× | 16/16 | 4.12 ns | 31.89 ns | 32.70 ns |
| Delta | 2.930 ms | 33.52 µs | 86.25× | 16/16 | 4.05 ns | 23.19 ns | 32.87 ns |

Choose refresh for frequent small writes. The sharded lookup cost more
in both modes. A read-heavy workload may favor a full snapshot. These
measurements exclude model decoding and make no claim about tokens/s.

The loader reuses the final index for temporary histogram offsets and
holds one scratch histogram per suffix. The published index has 256
reference-counted shards keyed by final token. Each update tracks at most
1,024 distinct keys between refreshes. A patch copies surviving rows in
affected shards while other shards stay shared. A frequent final token
can concentrate work in one shard. Retaining older generations keeps their
replaced shards alive. Peak resident memory was not measured.

Apple M3 Max, 16 cores, 31 of 64 GiB free, 2 GiB swap capacity, no heavy contenders.
`PROVENANCE: power=AC Power load=4.71 swap=476.19M canary=skipped powermode=2(high) ane=ok`

## Live backend comparison

[Recorded nanoseconds](backend_compare.txt) · [Release harness](../examples/backend_compare.rs)

```sh
cargo run --locked --release --features disk,turso-refresh --example backend_compare
```

The default stays in memory. For a new persistent store with a RAM-resident
index, prefer Turso. SQLite remains the lazy and Python-compatible option.
Neither optional backend replaces the other's file format.

With write-ahead logging, SQLite commits the small update faster than Turso
in 12/12 rounds, 0.189 against 0.437 ms. Turso still wins the initial update
and the 4,096 reads, which take 14.954 of SQLite's 15.122 ms. A store that is
written often and rarely read may favor SQLite.

| Path | Initial update to ready | Six changed suffixes to ready | 4,096 reads | Small update + reads |
| --- | ---: | ---: | ---: | ---: |
| Online + snapshot | 1.015 ms | 0.346 ms | 0.161 ms | 0.564 ms |
| SQLite live | 72.165 ms | 0.189 ms | 14.954 ms | 15.122 ms |
| Turso + refresh | 51.915 ms | 0.437 ms | 0.357 ms | 0.774 ms |

Each column reports a median. The last column sums the two measured
intervals within each round before taking the median. Turso won that
comparison against SQLite 12/12 times and against RAM 0/12 times.
Standalone `Memory::fit` took 0.871 ms for the initial static index.

Three warmups precede 12 rounds with rotating arm order. Each starts with
fresh stores. Setup, schema creation and cleanup are excluded. The initial
document has 4,096 distinct tokens and produces 12,282 suffixes. A second
four-token document changes six suffixes. Timings include the persistent
commit and any snapshot construction required to serve the update. RAM
keeps volatile counts. SQLite materializes corrections and queries them
through its reader. Turso persists counts and serves a sharded RAM snapshot.
The results compare the shipped APIs with their own defaults. They do
not isolate engine throughput or establish equal crash durability.

Queries split evenly between three-, two-, one-token matches and misses.
Every stored suffix is checked after each write and all query results are
compared outside the timed intervals. The benchmark excludes model decoding.

Apple M3 Max, 16 cores, 64 GiB, measured 2026-12-27 at `483329a`. Desktop
apps were open and the 15-minute load was still falling from 22.6. An
immediate second run gave the same ordering and win counts, with medians
within 5%. Small differences from older tables may be the machine.
`PROVENANCE: power=AC Power load=5.85 swap=2211.56M canary=skipped powermode=2(high)`

## Short Turso suffixes

These historical results cover the direct index at `9055cbf`. See the
[current adaptive implementation](#held-out-token-lookup) for the
held-out comparison and updated memory bound.

[Shortcut run](turso_short.txt) · [Baseline rerun](turso_short_baseline.txt) · [Harness](../examples/backend_compare.rs)

```sh
cargo run --locked --release --features disk,turso-short --example backend_compare
cargo run --locked --release --features disk,turso-refresh --example backend_compare
```

Same [live backend protocol](#live-backend-comparison). Each executable
interleaves RAM, SQLite and Turso over 12 measured rounds. The two binaries
ran separately. Compare RAM with Turso within each run for paired evidence.

| Run and path | Initial load | Small update | 4,096 reads | Update + reads |
| --- | ---: | ---: | ---: | ---: |
| Shortcut run, RAM | 0.996 ms | 337.6 µs | 176.8 µs | 529.0 µs |
| Shortcut run, Turso | 51.186 ms | 427.6 µs | 62.5 µs | 495.1 µs |
| Baseline rerun, RAM | 1.013 ms | 336.8 µs | 175.8 µs | 517.3 µs |
| Baseline rerun, Turso | 50.895 ms | 401.8 µs | 328.5 µs | 737.4 µs |

The shortcut beat RAM in 12/12 read batches and 8/12 update-plus-read
rounds. RAM won all 12 initial loads and all 12 isolated updates. The
library default stays in memory. These reads use immutable snapshots,
with no database queries or model generation in the read interval.

The synthetic document has a distinct final token at each position.
This favors the shortcut. Each eligible shard stores up to 128 slots
of 36 bytes, at most 1.125 MiB of slot payload across 256 shards per
generation. Unchanged shards remain shared. Each slot compares up to
three exact IDs and points into the existing score buffer. Incompatible
histories in one slot use the hash index, as do shards with any stored
key longer than three tokens. High ambiguity can erase the gain.

Apple M3 Max, 16 cores, no heavy contenders, 2 GiB swap capacity.
Shortcut run, 31 of 64 GiB free.
`PROVENANCE: power=AC Power load=5.88 swap=476.19M canary=skipped powermode=2(high) ane=ok`
Baseline rerun, 30 of 64 GiB free.
`PROVENANCE: power=AC Power load=5.91 swap=476.19M canary=skipped powermode=2(high) ane=ok`

## Held-out token lookup

[Corpus preparation](prepare_lookup.py) · [Release harness](../examples/backend_compare.rs)

The [live backend protocol](#live-backend-comparison) now accepts a token fixture.
Each stream uses 4,096 training IDs, a separate four-ID update and 4,099
held-out IDs. The final split gives 4,096 consecutive three-token prefixes,
each preceding a held-out token. No evaluation token enters the store.
We check all training and update suffixes and compare every query against
RAM and SQLite. These are lookup timings. Prediction accuracy and model
execution are outside the measurement.

The documentation and Rust streams come from repository revision
`9055cbfe564afc1f4fcf22b3e4db5082445c6da7`. They contain 1,213 and
690 distinct training IDs respectively. For 2,767 documentation queries
and 2,220 Rust queries the final ID had multiple predecessors in the
indexed documents. These two small technical samples share a project
and vocabulary. They cannot establish a general chat workload result.

```sh
work=$(mktemp -d)
curl -fsSL --proto '=https' -o "$work/tokenizer.json" \
  https://huggingface.co/mlx-community/pplx-decider-v1.1-27b-4bit/resolve/66383f28b37637658b02b8e82b1029598b138642/tokenizer.json
uv run bench/prepare_lookup.py "$work/tokenizer.json" "$work"
for mode in refresh short; do
  for stream in docs rust; do
    cargo run --release --locked --features "disk,turso-$mode" \
      --example backend_compare -- "$work/$stream.json"
  done
done
```

### Results and decision

[Raw nanoseconds](held_out.txt). Every row below uses the adaptive
`turso-short` binary. Each pair compares RAM and Turso within the same
round. The last column is the median of per-round sums.

| Stream | Backend | Initial load ms | Update µs | 4,096 reads µs | Update + reads µs |
|---|---|---:|---:|---:|---:|
| Documentation | RAM | 1.105 | 295.4 | 177.0 | 482.2 |
| Documentation | Turso | 40.472 | 428.4 | 184.5 | 614.8 |
| Rust | RAM | 0.915 | 245.3 | 185.8 | 435.2 |
| Rust | Turso | 32.369 | 414.5 | 148.4 | 568.0 |

Turso won 4/12 documentation and 12/12 Rust read batches. RAM won
24/24 initial loads, isolated updates and update-plus-read comparisons.
Keep RAM as default. For persistent stores, measure the read mix before
selecting the extra index.

Separate builds below provide descriptive comparisons only. Each entry
is the median time in µs for 4,096 Turso snapshot reads. The direct-only
version at `9795254` routes conflicting slots to the hash table. The
packed-only experiment was discarded after its synthetic regression.

| Stream | Plain refresh | Direct only | Packed only | Adaptive |
|---|---:|---:|---:|---:|
| Documentation | 289.6 | 244.6 | 196.9 | 184.5 |
| Rust | 259.1 | 204.6 | 155.3 | 148.4 |
| Synthetic | — | 59.9 | 259.5 | 64.2 |

Each refreshed shard tries direct indexing first. Conflicting histories
use a packed table with up to 1,024 slots of 16 bytes each. Each token
occupies 21 bits after adding one, so no shorter suffix can alias a
longer one. Unsupported shapes and saturated six-slot probe windows
use exact hash lookup. Each shard retains at most one shortcut, up to
4 MiB of slot payload per generation across 256 shards. The index stores
ranges into existing correction buffers. Existing readers retain old shards.

Apple M3 Max, 16 cores, 30 of 64 GiB free, 2 GiB swap capacity, no heavy contenders.
The following preflights cover the plain and direct corpus runs, the
packed runs with synthetic direct control, and the adaptive runs, in order.

```text
PROVENANCE: power=AC Power load=5.60 swap=476.19M canary=skipped powermode=2(high) ane=ok
PROVENANCE: power=AC Power load=3.67 swap=476.19M canary=skipped powermode=2(high) ane=ok
PROVENANCE: power=AC Power load=4.24 swap=476.19M canary=skipped powermode=2(high) ane=ok
```

## Held-out dialogue

[Preparation](prepare_dialogue.py) · [Harness](../examples/backend_compare.rs) · [Raw nanoseconds](dialogue.txt)

The source is [MultiWOZ 2.2](https://github.com/budzianowski/multiwoz/tree/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/data/MultiWOZ_2.2).
Use the first JSON file from each official train and test split. The
preparation script verifies both files and the tokenizer, rejects duplicate
conversation IDs and preserves turn order. No dialogue text is committed.

Three cohorts start at offsets 0, 128 and 256 in each file. Within each
cohort, take the first 4,096 training IDs, then four IDs from the next
training conversation as a separate update. Test conversations supply
4,096 prefix queries. Every three-ID prefix precedes a held-out next
token. Each conversation starts a fresh history. Test tokens never enter
the index. The harness checks the learned suffixes after both writes and
all queried corrections after the update against RAM and SQLite.

The plain condition joins utterances with newlines. The labeled condition
prefixes each utterance with its speaker and a colon. Both have the same
token budget. Labels consume tokens, so the two conditions cover different
amounts of dialogue. They do not isolate the effect of adding a label to
the exact same content. These are task-oriented dialogues, a narrower
sample than unrestricted chat. No model generation is timed.

```sh
work=$(mktemp -d)
root=https://raw.githubusercontent.com/budzianowski/multiwoz/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/data/MultiWOZ_2.2
for split in train test; do
  curl -fsSL --proto '=https' -o "$work/$split.json" "$root/$split/dialogues_001.json"
done
curl -fsSL --proto '=https' -o "$work/tokenizer.json" \
  https://huggingface.co/mlx-community/pplx-decider-v1.1-27b-4bit/resolve/66383f28b37637658b02b8e82b1029598b138642/tokenizer.json
uv run bench/prepare_dialogue.py "$work/tokenizer.json" "$work"
for mode in short refresh; do
  cargo build --locked --release --features "disk,turso-$mode" --example backend_compare
  for fixture in "$work"/plain?.json "$work"/roles?.json; do
    target/release/examples/backend_compare "$fixture"
  done
done
```

### Dialogue results

Each row pools 12 measured rounds per cohort for 36 rounds, following
three warmups per cohort. Repeated timings on the same text are not
independent corpus samples. The last column takes the median of within-round
sums. RAM and Turso rotate order alongside SQLite within each executable.
The two Turso variants run in separate executables.

| Text | Path | Initial load ms | Update µs | 4,096 reads µs | Update + reads µs |
|---|---|---:|---:|---:|---:|
| Plain | RAM in short run | 0.987 | 276.2 | 209.4 | 496.6 |
| Plain | Turso short | 35.282 | 448.4 | 152.4 | 606.0 |
| Plain | RAM in refresh run | 0.967 | 270.3 | 205.1 | 490.6 |
| Plain | Turso refresh | 35.528 | 420.9 | 267.3 | 700.2 |
| Labeled | RAM in short run | 0.929 | 248.9 | 174.3 | 428.7 |
| Labeled | Turso short | 32.253 | 432.3 | 142.4 | 571.1 |
| Labeled | RAM in refresh run | 0.905 | 247.2 | 177.9 | 434.9 |
| Labeled | Turso refresh | 32.898 | 405.3 | 248.2 | 670.3 |

The short index won 72/72 read batches against RAM. Plain refresh won
0/72. RAM won all 144 comparisons for initial construction, isolated updates
and update plus reads. Both Turso configurations beat SQLite in all paired
update-plus-read rounds. The short index accelerates repeated reads of a
resident snapshot. Keep RAM as the general default.

Apple M3 Max, 16 cores, 30 of 64 GiB free, 2 GiB swap capacity, no heavy contenders.
`PROVENANCE: power=AC Power load=4.75 swap=476.19M canary=skipped powermode=2(high) ane=ok`

## Short index for RAM snapshots

[Raw nanoseconds](ram_short.txt) · [Release harness](../examples/ram_short.rs) · [Shared index](../src/short.rs)

The optional `ram-short` feature adds no runtime dependencies. It reuses
the exact index from Turso without a database. Call `prepare_short_index()`
on a frozen single-table snapshot. Repeated calls reuse a successful index.
Empty, split or unsupported tables retain normal lookup. The packed table
is limited to 262,144 slots of 16 bytes. An occupied probe window falls
back to the original hash index. Correction values remain in their original
buffer. Preparing the index does allocate memory.

| Held-out stream | Prepare µs | Ordinary µs | Indexed µs | Prepare + indexed µs | Wins including preparation |
|---|---:|---:|---:|---:|---:|
| Documentation | 112.0 | 193.7 | 105.8 | 217.7 | 0/32 |
| Rust | 63.2 | 205.5 | 77.9 | 141.6 | 32/32 |
| Dialogue, plain | 71.5 | 202.2 | 90.2 | 162.7 | 96/96 |
| Dialogue, labeled | 64.4 | 176.8 | 74.3 | 140.1 | 96/96 |

The indexed snapshot won 256/256 warmed batches of 4,096 lookups. Adding
preparation to one warmed batch reversed the documentation result. Keep
preparation explicit. The sum is calculated per pair before taking the
median. It excludes creation of the ordinary snapshot, which both paths
require. This benchmark measures neither cold-cache latency nor generation.

Use the [technical](#held-out-token-lookup) and [dialogue](#held-out-dialogue)
preparation commands in the same work directory. The example uses the
`tensors` feature for the fixture JSON reader only.

```sh
cargo run --locked --release --features ram-short,tensors --example ram_short -- \
  "$work/docs.json" "$work/rust.json" "$work/plain0.json" "$work/roles0.json" \
  "$work/roles1.json" "$work/plain1.json" "$work/plain2.json" "$work/roles2.json"
```

For each of eight fixtures, two snapshots come from identical counts
after the update. The harness alternates build assignment and read order,
checks all training and update suffixes and held-out queries for equality,
discards four warmups and records 32 pairs. Both arms use the same executable.
The earlier storage comparisons use ordinary RAM and separate benchmark
runs. Their values should not be combined into paired ratios here.

Apple M3 Max, 16 cores, 30 of 64 GiB free, 2 GiB swap capacity, no heavy contenders.
`PROVENANCE: power=AC Power load=5.33 swap=476.19M canary=skipped powermode=2(high) ane=ok`

## First use of the RAM index

[Raw timings](ram_first.txt) · [Harness](../examples/ram_short.rs) · [Implementation](../src/short.rs)

The earlier [RAM comparison](#short-index-for-ram-snapshots) added preparation
time to a warmed lookup measurement. This run times preparation and the
first 4,096 queries together, before parity checks touch either snapshot.
Both snapshots already exist when the timer starts. This measures first
use of a new snapshot, without flushing hardware caches.

| Workload | Old preparation µs | New preparation µs | First ordinary µs | First including preparation µs | Warm ordinary µs | Warm indexed µs |
|---|---:|---:|---:|---:|---:|---:|
| Documentation | 112.4 | 92.6 | 187.8 | 200.6 | 187.0 | 104.0 |
| Rust | 63.2 | 50.8 | 201.5 | 125.8 | 199.8 | 71.6 |
| Plain dialogue | 72.3 | 59.8 | 200.6 | 146.6 | 198.9 | 87.2 |
| Labeled dialogue | 65.6 | 53.1 | 175.2 | 126.2 | 175.6 | 71.7 |

All columns use medians. Only the first numeric column comes from the
old binary. Preparation dropped 17–20% across these fixtures. In the new
binary, the indexed path won 7/64 first batches on documentation and
448/448 across Rust and dialogue. It won 512/512 warmed batches. Keep
preparation explicit for repeated use. The 4 MiB slot limit is unchanged.
An unsupported key can now cause temporary slots to be allocated and
discarded during validation. The original table remains usable.

Use the eight inputs from the RAM comparison. Build the same harness
twice, with `src/short.rs` from `d39580a` for the baseline and the new
version for the trial. Use a disposable checkout for the baseline.

```sh
cargo build --locked --release --features ram-short,tensors --example ram_short
# Save the two executables as "$work/base" and "$work/trial".
for arm in base trial trial base; do
  for fixture in docs rust plain0 roles0 roles1 plain1 plain2 roles2; do
    "$work/$arm" "$work/$fixture.json"
  done
done
```

Each binary discards four warmups per fixture and records 32 pairs per
invocation. Construction order and timed read order are independently
balanced. Each pair checks stored suffixes and held-out queries before
the warmed measurement. Comparisons between binaries are descriptive.
The within-binary ordinary and indexed read samples are paired.

Apple M3 Max, 16 cores, 30 of 64 GiB free, 2 GiB swap capacity, no heavy contenders.
`PROVENANCE: power=AC Power load=4.19 swap=476.19M canary=skipped powermode=2(high) ane=ok`

A second run compared linear probing with a discarded odd stride derived
from bits 24 and up of the multiplicative hash, masked to the table size
and ORed with one. The stride increased median warmed lookup time in
each group. The shipped implementation keeps linear probing. See
[probe timings](ram_stride.txt), with the same machine and memory state.
`PROVENANCE: power=AC Power load=3.46 swap=476.19M canary=skipped powermode=2(high) ane=ok`

## Compact offsets

[Slot byte counts](compact_bytes.txt) · [Raw timing pairs](compact_short.txt) · [Harness](../examples/ram_short.rs)

The optional `compact-short` modifier stores both ends of a correction
range as 16-bit integers when the exclusive end fits. Each packed slot
keeps its full 64-bit key. Direct histories are unchanged. The choice is
per table, including each Turso shard. A table with 65,536 or more
corrections still uses 32-bit offsets. The worst-case limit remains 4 MiB.

All eight RAM fixtures used 16,384 slots. Their payload fell from
262,144 to 196,608 bytes. The counter excludes the original index,
correction values, allocation overhead and table headers. It counts
shared shards once per snapshot. Adding counts across snapshots can
double-count shared storage.

| Workload | Wide warmed µs | Compact warmed µs | Wide first use µs | Compact first use µs |
|---|---:|---:|---:|---:|
| Documentation | 105.3 | 109.4 | 206.0 | 206.0 |
| Rust | 74.4 | 84.9 | 126.7 | 137.7 |
| Plain dialogue | 85.6 | 92.9 | 146.8 | 153.8 |
| Labeled dialogue | 70.8 | 79.8 | 124.0 | 133.8 |

Each batch has 4,096 queries.
First use includes preparation. Results are medians of 64 pairs per
technical fixture and 192 per dialogue category per executable.
The two executables ran separately, so comparisons across builds are
descriptive. Only the RAM path was timed. Turso uses the same offset
selection and has separate correctness tests.

Use the fixtures from [first use](#first-use-of-the-ram-index) and run
each binary on a quiet machine. The label `trial` denotes compact offsets.

```sh
cargo build --release --locked --example ram_short --features ram-short,tensors
cp target/release/examples/ram_short "$work/wide"
cargo build --release --locked --example ram_short --features ram-short,tensors,compact-short
cp target/release/examples/ram_short "$work/trial"
for arm in wide trial trial wide; do
  for fixture in docs rust plain0 roles0 roles1 plain1 plain2 roles2; do
    "$work/$arm" "$work/$fixture.json"
  done
done
```

Apple M3 Max, 16 cores, 33 of 64 GiB free, 2 GiB swap capacity, no heavy contenders.
`PROVENANCE: power=AC Power load=4.19 swap=476.19M canary=skipped powermode=2(high) ane=ok`

## Generalization: foils on unseen wording

[Raw results](generalization.json) · [Harness](../examples/generalization.rs)

Recall on one trained prompt cannot settle the paper's near-miss problem:
a successful lookup can still be wrong when the same suffix appears in a
different question. This cell measures the memory boundary on wording the
memory was not fitted on. A deterministic fixture (seeded splitmix64) builds
64 questions, each a discriminator, filler tokens and a four-token tail that
decides one target token. The decisive 2-gram pairs are unique across
questions. Every question contributes `K` copies of its main document plus
one noise document whose second tail maps to the same target with singleton
counts. Probes:

- `recall_main` — the trained decisive windows (orders 2–5);
- `recall_noise` — the singleton noise windows;
- `transfer` — the trained decisive suffix behind novel filler tokens
  (unseen wording, decisive suffix intact);
- `foil_main` / `foil_noise` — a novel token followed by a trained tail
  pair, with a different question's target as truth (any fire is a flip);
- `novel` — all-novel probes, which must decline.

| K | min_count | memory | recall_main | recall_noise | transfer | foil_main flip | foil_noise flip | novel decline |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | full | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1 | 2 | disc-only | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| 1 | 4 | empty | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| 1 | 5 | empty | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| 4 | 1 | full | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 4 | 2 | main-only | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| 4 | 4 | main-only | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| 4 | 5 | disc-only | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |

Three findings. First, recall transfer is total: because lookup keys on the
final suffix only, re-wording everything before the decisive tail changes
nothing — transfer and recall sit at 1.000 in every cell that keeps the
rows. The same locality is the failure mode: the foil probes share the
decisive suffix with a different question and the memory fires the trained
target every time (`foil_main` flip 1.000 wherever the row survives), so
suffix-only memory cannot distinguish questions by suffix alone. Second, the
`fit_with` count floor removes exactly the singleton-driven flips: at K=4,
`min_count` 2 or 4 keeps `recall_main` and `transfer` at 1.000 while
`foil_noise` flips fall from 1.000 to 0.000 — the floor trades the singleton
foil surface away at no recall cost on repeated windows. It cannot touch
repeated-window flips (`foil_main` stays 1.000), because those rows are the
recall. Third, unseen sequences decline everywhere: `novel` decline is 1.000
in all eight cells, and the "disc-only" rows show that a floor above a
window class keeps only windows repeated enough to clear it (the
question-identity windows count K+1 across the main and noise copies and
survive floors 2 and 5 — they are never probed, so every probe family reads
as declined).

Weights of surviving rows are unchanged by the floor (normalized counts),
so a consumer gating on `apply` strength keeps its margin: singleton rows
carry a mean top weight of 9.181 (the uniform-row weight at l1 0.05 over
512 tokens), identical for recall and foil fires at `min_count` 1 — the
memory boundary alone does not separate a recalled correction from a
flip-prone one; only the count floor does, and only below the floor.

The fixture is synthetic with one target per question and unique decisive
pairs; it cannot predict production suffix distributions. No timing claims
are made. Run: `cargo run --release --example generalization [out.json]`.

Apple M3 Max. Measured 2026-12-27, seed `0x5EED_0000_0000_0015`, commit
24c2a31 claim.
