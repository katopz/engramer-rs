# Comparing CPU suffix memory

From the crate root, point PYTHONPATH at the source tree of
[Engramer at 5fa9ef4](https://github.com/Summer110622/Engramer/tree/5fa9ef421521936881c7a5ce3aa2789ae7b97ec2).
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
