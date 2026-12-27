# engramer-rs

Learn sparse next-token corrections from token IDs, then add them to a model's scores. This Rust port of [Engramer ver.0.03](https://github.com/Summer110622/Engramer/tree/dbb9cd1af74257a93d5482c61569f0541585cce2) needs no Python runtime. The default build uses only the standard library.

[Paper README](https://raw.githubusercontent.com/Summer110622/Engramer/refs/heads/main/paper/README.md) · [KatGPT Research 716](https://github.com/katopz/katgpt-rs/blob/develop/.research/716_Engramer_Sparse_Residual_Memory.md) · [SQLite measurements](bench/README.md#sqlite-lookup-latency) · [Turso compatibility](bench/README.md#turso-compatibility)

## Upstream tracking

The port is built and verified against a pinned upstream commit. The
housekeeping lane re-checks the pin against the live upstream HEAD
(`git ls-remote <upstream-url> HEAD`); on drift, re-run the compatibility
checks (the pinned upstream source on `PYTHONPATH`, per [Verify](#verify)),
update the port, and bump the pin in the same commit.

- upstream-url: https://github.com/Summer110622/Engramer
- upstream-pin: `6676ecf4f3118e2a1b8e1afe4f8ded63fd833b2e` (still labelled
  ver.0.03) — the commit the port and its exchange checks are verified against,
  synced 2026-12-27. The published timings were measured against
  `dbb9cd1af74257a93d5482c61569f0541585cce2`. Upstream's gradient-trained
  prediction heads are [out of scope](BOUNDARY.md#does-not-own).
- upstream-checked: `6676ecf4f3118e2a1b8e1afe4f8ded63fd833b2e` on 2026-12-27 —
  no drift. Re-check with `git ls-remote https://github.com/Summer110622/Engramer HEAD`;
  on drift, re-run the compatibility checks (the pinned upstream source on
  `PYTHONPATH`, per [Verify](#verify)), port the new mechanisms, and bump the
  pin in the same commit as the re-sync.
- derived consumers: katgpt-rs Research 716 (the distillation) · riir-infer
  issues 1348/1349 (suffix census; bytegram, deferred) · riir-reflex bench 215
  (suffix-correction arm, closed negative) · the public riir.ai research card.

## Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/card-dark.png">
  <img alt="engramer-rs card. Python suffix memory ported to Rust: fit 65.48 ms vs 3.28 ms (19.98x), lookup 33.24 ms vs 1.28 ms (25.99x), parallel Turso scoring 3.08x at 1,024 rows and 3.40x at 4,096 rows, parity with weights within 2e-7." src="bench/card-light.png">
</picture>

[Parallel Turso snapshot scoring](bench/README.md#parallel-scoring-from-a-turso-snapshot)
on four CPU workers reached **3.08×** at 1,024 rows and **3.40×** at 4,096
against serial scoring. Both paths used the same frozen snapshot with zero
measured Rust allocations during warmed scoring. See [usage](#turso-and-parallel-scoring).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/chart-dark.svg">
  <img alt="Apple M3 Max. Python and Rust median fit times 65.48 and 3.28 ms. Lookup 33.24 and 1.28 ms." src="bench/chart-light.svg">
</picture>

On an Apple M3 Max, Rust fit the memory **19.98× faster** than Python with four Rust workers and delivered **25.99× the lookup throughput** on one thread on 32,768 synthetic tokens and 32,768 queries. The lookup comparison includes Python building a dictionary and Rust borrowing a slice. It measures the public APIs. Tokenization, model execution and generation are outside the timers. Both arms retained the same 108,365 contexts and 121,820 coefficients; every queried candidate set matched; the maximum absolute weight difference after decimal output was below 2 × 10⁻⁷. Re-measured 2026-12-19 at the ver.0.03 pin on the same fixture (medians of seven rounds; the ver.0.02-era headline was 19.13× / 26.30×).

```text
PROVENANCE: power=AC Power load=5.61 swap=468.19M canary=skipped powermode=2(high) ane=ok
```

[Reproduce the comparison](bench/README.md) · [Raw timings](bench/results.json) · [Research and distillation](.research/001_Engramer.md)

### What's new in the ver.0.03 port

The ver.0.03 mechanisms are ported behind `engramer::semantic` (plus guarded
continuations in `generation`). All parity tests replay the upstream Python
scenario suite; numeric goldens come from the pinned oracle.

- **Scope-aware semantic routing** (`semantic::SemanticIndex`): scope terms
  with vetoes, Japanese/English negation handling, per-bucket hard-negative
  mining and a shared ridge projection. Cost on the mechanism fixture (200
  prompts, 40 numeric buckets, 320 alias rows, 40 negatives, 120 pool rows,
  `hard_k` 8): **2.71 ms per fit**. Route lookup: **0.61 µs per query**
  (2,048 queries, medians of 15 interleaved arms after 2 warmups, release
  build).
- **Calibrated semantic gates** (`SemanticGate::calibrated`): the discrete
  threshold sweep is ported exactly — pairwise boundary sweep, grouped equal
  scores, the `(utility, -fp, -wrong, width, cutoff)` tie ordering.
  **0.30 ms** per 512-query calibration set.
- **Guarded multi-token corrections** (`Processor::continuation`): answer
  paths bound per owner, memory-supported prefixes only, divergence stops
  correction, and the shared scatter keeps overflow from writing an infinity
  or a NaN. **0.008 ms per 256-row × 4-step batch** against **0.005 ms** for
  the single-token processor — a ~60% premium on a microsecond-class path.

```text
PROVENANCE: power=AC Power load=3.83 swap=468.19M canary=skipped powermode=2(high) ane=ok
```

The generation cells below were re-measured 2026-12-20 at the ver.0.03 pin
after re-downloading the SmolLM2 checkpoint.

### What changed in Rust

On the same fixture, a separate [nine-round comparison against a433268](bench/README.md#rust-optimization) reduced median fit time from **35.60 ms to 3.21 ms**. Every training suffix and test query returned the same candidate IDs and f32 weight bits. Single-target counts stay inline. The solver computes their common weight once, and each output table stores its corrections contiguously.

The default `parallel-fit` feature splits batch fitting across two to four suffix orders when each order has at least 8,192 transitions and enough logical CPUs are available. Use `--no-default-features` for serial fitting. Both modes use the same compact layout. Online updates remain serial.

### End-to-end generation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/generation-dark.svg">
  <img alt="Median time for 12 tokens on SmolLM2-135M. Python 91.36 ms and Rust via pipes 92.58 ms." src="bench/generation-light.svg">
</picture>

**Effectively tied.** On a single familiar prompt, both adapters reproduced all 12 expected tokens on every run. The unmodified model diverged. Both arms used the same frozen FP16 model and Transformers generation loop on Apple MPS. The Rust arm also sent sparse corrections through a pipe. These results measure recall on that prompt and give no evidence of a general generation speedup.

[Protocol](bench/generation.md) · [Token IDs and timings](bench/generation.json)

### Native Rust generation on Metal

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/native/chart-dark.svg">
  <img alt="SmolLM2-135M in Rust. Uncorrected 43.83 ms, host selection 44.84 ms, Metal selection 44.29 ms for 12 tokens." src="bench/native/chart-light.svg">
</picture>

The Rust host runs the entire decode loop in process. Both corrected paths recalled all 12 tokens on every run. Metal selection won four of seven rounds by elapsed time, too little evidence to prefer it over reading logits back to the host. The uncorrected model missed the continuation. The earlier MPS experiment used a different inference engine, so its timings cannot isolate the effect of removing IPC.

[Native benchmark and reproduction](bench/native/README.md) · [Raw samples](bench/native/results.json)

## Use it

```sh
cargo add --git https://github.com/katopz/engramer-rs --branch main engramer
```

```rust
use engramer::Memory;

fn main() -> Result<(), String> {
    let docs = [vec![1, 2, 3], vec![4, 2, 5]];
    // Vocabulary size, shortest suffix, longest suffix, L1 penalty
    let memory = Memory::fit(&docs, 6, 1, 2, 0.05)?;
    let mut scores = [0.0; 6];
    memory.apply(&[1, 2], &mut scores, 1.0)?;
    assert!(scores[3] > 0.0);
    assert_eq!(memory.lookup(&[2]).len(), 2);
    Ok(())
}
```

Keep documents separate and use the same vocabulary at fit and decode time. Each call finds the longest suffix with a nonzero correction. A miss leaves scores unchanged.

| API | What it does |
|---|---|
| `Online::update` and `snapshot` | Accumulate counts in RAM and rebuild a static snapshot. Set the minimum count with `Config`. |
| `Online::with_reference` | Fit residuals against frozen logits supplied for each isolated suffix. |
| `routing::PromptIndex` and `ConfidenceGate` | Match normalized prompts using caller-supplied embeddings and numeric identifiers. Apply the accepted canonical prompt's correction on the first step only. |
| `semantic::SemanticIndex`, `SemanticGate`, `Scope` | ver.0.03 scope-aware routing: negation-aware candidates, per-bucket hard-negative mining, a shared ridge projection, calibrated gates and exact canonical replay. Costs and parity: [What's new](#whats-new-in-the-ver003-port). |
| `tensors` feature | Read and write engramer-v1 safetensors bytes with an optional vocabulary fingerprint. |
| `compact-short` modifier | Combine with `ram-short` or `turso-short` to reduce eligible packed slots from 16 to 12 bytes. |
| `ram-short` feature | Prepare a short suffix index on a frozen RAM snapshot without adding dependencies. |
| `turso-short` feature | Choose direct or packed short suffix lookup per refreshed shard. Includes `turso-refresh`. |
| `turso-refresh` feature | Reuse immutable shards across updates from one Turso writer. Includes `turso`. |
| `turso` feature | Persist uniform counts in a separate Turso database and build a shared serving snapshot. Includes `parallel-apply`. |
| `parallel-apply` feature | Apply corrections to disjoint score rows using Rayon with any in-memory snapshot. |
| `Config::guarded`, `Processor::guarded`, `guarded::verify` | Conservative orders, counts and strength, and a filter that keeps only documents your checker approves. |
| `disk` feature | Query static snapshots with `SsdMemory` or incrementally refit changed suffixes with `OnlineMemory`. Token-only writes omit the tokenizer hash. |
| `lora` feature | Fit reduced-rank ridge factors from calibration matrices and compute intermediate hidden-state deltas. |

The host supplies tokenization, Unicode normalization, embeddings and model execution. Keep tokenizer identity consistent across the model, prompt index and memory.

## Choosing storage

For repeated reads from a RAM snapshot, enable `ram-short` and call
`prepare_short_index()` once before sharing the snapshot. It returns
`false` when the index cannot be built. Lookup remains exact either way.

```rust
# #[cfg(feature = "ram-short")]
# {
let mut memory = engramer::Memory::fit(&[vec![1, 2, 3, 4]], 8, 1, 3, 0.001)?;
assert!(memory.prepare_short_index());
assert_eq!(memory.lookup(&[1, 2, 3])[0].0, 4);
# }
# Ok::<(), String>(())
```

[First-use measurements](bench/README.md#first-use-of-the-ram-index) include
preparation and the first 4,096 lookups. The index paid for itself on
Rust and dialogue within one batch. Documentation needed reuse. The index uses up to 4 MiB of extra slot
storage. Use a single frozen table, such as `Online::snapshot()`. Parallel
fits split across multiple tables keep ordinary lookup. The Turso comparisons
below use the ordinary RAM baseline.

Use the in-memory default for speed when counts need no persistence.
For new persistent stores with one writer and room for a serving snapshot,
start with `--features turso-refresh`. Use `disk` for existing SQLite files,
Python interoperability or lazy access to indexes larger than RAM.

In the [live backend comparison](bench/README.md#live-backend-comparison),
one small update and 4,096 lookups took 0.564 ms in RAM, 0.774 ms with
Turso and 15.122 ms with SQLite. The Turso path serves reads from RAM.
SQLite commits the small update itself faster, 0.189 against 0.437 ms.

For short contexts, try `--features turso-short` with `refresh()`. The
[held-out benchmark](bench/README.md#held-out-token-lookup) measured 4,096
lookups in 148 µs on Rust source and 185 µs on documentation. RAM took
186 µs and 177 µs respectively and won every combined write-and-read
round. The optional index uses up to 4 MiB of extra slot storage per
snapshot generation, with unchanged shards shared between readers.

On [held-out MultiWOZ dialogues](bench/README.md#held-out-dialogue),
`turso-short` won all 72 read batches against RAM. Including the update
reversed every result. Each read batch contains 4,096 lookups.

![Dialogue latency for RAM and Turso short](bench/dialogue.svg)

For memory-constrained readers, use `--features ram-short,compact-short`
or `--features turso-short,compact-short`. Call `memory.short_index_bytes()`
to inspect the slot payload. The [compact comparison](bench/README.md#compact-offsets)
measured 25% less slot storage and 4–14% higher warmed read latency on the RAM
fixtures. Keep wide offsets for speed. Tables with more than 65,535
corrections retain wide offsets automatically.

## Runtime integration

- Use `generation::Processor::suffix` at every decode step or bind accepted canonical prompts with `Processor::first`. The latter keys corrections by the full padded input so repeated and reordered beams keep their own routes. Rejected prompts and longer prefixes receive no update. Pass a flat score buffer to `apply_batch` or scatter `corrections` on the device with `strength()`. For multi-token answers, bind one memory-supported continuation path per accepted prompt with `Processor::continuation`: divergence, a missing step or the end of the path stops correction, and rebind after memory or route updates.
- Enable `disk` for a persistent writer. Create a database once with `disk::OnlineMemory::create`, then reopen with `open`. Each `update` commits counts, fitted rows and metadata together. Use one writer and separate readers on a local filesystem. The database uses SQLite's write-ahead log, so readers keep the last commit during an update. `open` migrates an older database, which needs its other connections closed. `save_ssd` refuses to replace an existing database. To export again, delete it with its `-wal` and `-shm` files or use a new directory.
- For broad corpora or model-written text, start from `Config::guarded` and `Processor::guarded`, and pass new documents through `guarded::verify` with your own checker before `update`. These settings reduce interference. They do not check facts.
- Enable `tensors` to exchange prompt indexes with `PromptIndex::{to_safetensors,from_safetensors}`, semantic indexes with `SemanticIndex::{to_safetensors,from_safetensors}` and `SemanticProjection::{to_safetensors_bytes,from_safetensors_bytes}`, and gates with `ConfidenceGate::{to_json,from_json}` plus the semantic-gate JSON. Supply the original tokenizer fingerprint and encoder identifier.
- Enable `lora,tensors` to call `Factors::to_peft`. Write the returned bytes to `adapter_config.json` and `adapter_model.safetensors` in the same directory. The [PEFT example](examples/peft.rs) maps sparse columns back to the model vocabulary.

## Turso and parallel scoring

Enable `turso-refresh` for native Rust persistence alongside the existing SQLite
backend. Use a trusted local directory and one writer. The new file is
`engramer.turso`. It uses ordinary rowid tables and leaves
`engramer.sqlite3` untouched. There is no automatic migration.

```rust,no_run
# #[cfg(feature = "turso-refresh")]
# async fn demo(dir: &std::path::Path, docs: &[Vec<u32>], prefixes: &[Vec<u32>], scores: &mut [f32]) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
use engramer::{Config, generation::Processor, turso_store::TursoStore};

let cfg = Config { vocab: 128, min: 1, max: 5, min_count: 1, l1: 0.001 };
let mut store = TursoStore::create(dir, cfg).await?;
store.update(docs).await?;
let snapshot = store.refresh().await?;
let processor = Processor::suffix(&snapshot, 0.75)?;
processor.apply_batch_parallel(prefixes, scores, 128)?;
# Ok(())
# }
```

Call `TursoStore::open(dir).await?` on restart. Each update commits counts
atomically. Load a fresh snapshot after a group of updates. Readers can
finish using an older snapshot while the writer commits the next batch.
Use the same token vocabulary across updates. Each count must fit a signed
64-bit integer.

**Zero-copy scope.** From borrowed token prefixes through lookup to in-place
score updates, workers share the existing correction slices. Turso reads
and snapshot construction allocate and copy data. `snapshot()` always
reads all counts. For lazy reads of a larger-than-RAM table use `disk`.

With the smaller feature set `turso`, use `store.snapshot().await?` instead.
For incremental refresh, keep one writer per database.
After the first scan, unchanged refreshes return the same `Arc<Memory>`.
After updates, the writer reads changed suffixes and rebuilds only affected
shards. More than 1,024 distinct pending suffixes trigger a full reload.
Readers holding older snapshots keep their shards alive. After external
count changes, stop the other writer and call `store.invalidate()` before
refreshing. See the [refresh comparison](bench/README.md#turso-refresh).

For repeated batches, create the Rayon pool once and run the outer scoring
loop inside `pool.install` as in the [executable example](examples/turso_batch.rs).
The parallel API stays serial below 1,024 rows or in a one-worker pool.
Use `apply_batch` directly if requests already run on independent workers.

## Verify

```sh
cargo test --all-features
cargo clippy --all-features --all-targets -- -D warnings
```

With the pinned upstream source on PYTHONPATH as in the [benchmark setup](bench/README.md), run the compatibility checks from the project root.

```sh
uv run --no-project --with numpy==2.4.6 --with safetensors --with huggingface-hub python bench/exchange.py
uv run --no-project --with numpy==2.4.6 --with safetensors --with huggingface-hub python bench/prompts.py
uv run --no-project --python 3.12 bench/peft.py
```

These exercise bidirectional static and incremental SQLite, safetensors, prompt indexes and gate JSON. The PEFT test uses a tiny locally initialized GPT-2. It checks the selected tokens, untouched output columns and restoration after disabling the adapter.

The ver.0.03 parity suite is fully offline and needs no Python: `cargo test --all-features --test semantic --test projection --test continuation` replays the upstream scenario fixtures with Python-computed numeric goldens (`tests/fixtures/projection_augmented.json`, regenerated by `bench/golden003.py` against the pinned oracle).

MIT · [Rust license](LICENSE) · [Upstream license](LICENSE.upstream)

[Implementation history and SIMD decisions](.docs/001_runtime.md)
