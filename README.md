# engramer-rs

Learn sparse next-token corrections from token IDs, then add them to a model's scores. This Rust port of [Engramer ver.0.02](https://github.com/Summer110622/Engramer/tree/5fa9ef421521936881c7a5ce3aa2789ae7b97ec2) needs no Python runtime. The default build uses only the standard library.

[Paper README](https://raw.githubusercontent.com/Summer110622/Engramer/refs/heads/main/paper/README.md) · [KatGPT Research 716](https://github.com/katopz/katgpt-rs/blob/develop/.research/716_Engramer_Sparse_Residual_Memory.md) · [SQLite measurements](bench/README.md#sqlite-lookup-latency) · [Turso compatibility](bench/README.md#turso-compatibility)

## Upstream tracking

The port is built and verified against a pinned upstream commit. The
housekeeping lane re-checks the pin against the live upstream HEAD
(`git ls-remote <upstream-url> HEAD`); on drift, re-run the compatibility
checks (the pinned upstream source on `PYTHONPATH`, per [Verify](#verify)),
update the port, and bump the pin in the same commit.

- upstream-url: https://github.com/Summer110622/Engramer
- upstream-pin: `5fa9ef421521936881c7a5ce3aa2789ae7b97ec2` (ver.0.02) — the
  commit the port's measurements and exchange checks were verified against
- upstream-checked: `dbb9cd1af74257a93d5482c61569f0541585cce2` on 2026-12-19 —
  upstream moved: ver.0.03 (`a10aac4`, 2026-12-18) adds semantic routing,
  identity-regularized alignment, hard-negative mining, scope-aware gates and
  guarded multi-token corrections. The port still tracks ver.0.02; a re-sync
  is owed only if a ver.0.03 mechanism is wanted — measured verdicts to date
  (Research 716; the reflex bench-215 rejection) stay negative on decision
  use, so this drift is tracked, not urgent.
- derived consumers: katgpt-rs Research 716 (the distillation) · riir-infer
  issues 1348/1349 (suffix census; bytegram, deferred) · riir-reflex bench 215
  (suffix-correction arm, closed negative) · the public riir.ai research card.

## Performance

[Parallel Turso snapshot scoring](bench/README.md#parallel-scoring-from-a-turso-snapshot)
on four CPU workers reached **3.08×** at 1,024 rows and **3.40×** at 4,096
against serial scoring. Both paths used the same frozen snapshot with zero
measured Rust allocations during warmed scoring. See [usage](#turso-and-parallel-scoring).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/chart-dark.svg">
  <img alt="Apple M3 Max. Python and Rust median fit times 64.07 and 3.35 ms. Lookup 32.08 and 1.22 ms." src="bench/chart-light.svg">
</picture>

On an Apple M3 Max, Rust fit the memory **19.13× faster** than Python with four Rust workers and delivered **26.30× the lookup throughput** on one thread on 32,768 synthetic tokens and 32,768 queries. The lookup comparison includes Python building a dictionary and Rust borrowing a slice. It measures the public APIs. Tokenization, model execution and generation are outside the timers.

Across seven measured pairs, both implementations retained 108,365 contexts and 121,820 coefficients. All queried candidate sets matched. Maximum absolute weight difference after decimal output was below 2 × 10⁻⁷.

[Reproduce the comparison](bench/README.md) · [Raw timings](bench/results.json) · [Research and distillation](.research/001_Engramer.md)

### What changed in Rust

On the same fixture, a separate [nine-round comparison against a433268](bench/README.md#rust-optimization) reduced median fit time from **35.60 ms to 3.21 ms**. Every training suffix and test query returned the same candidate IDs and f32 weight bits. Single-target counts stay inline. The solver computes their common weight once, and each output table stores its corrections contiguously.

The default `parallel-fit` feature splits batch fitting across two to four suffix orders when each order has at least 8,192 transitions and enough logical CPUs are available. Use `--no-default-features` for serial fitting. Both modes use the same compact layout. Online updates remain serial.

The following generation measurements predate the fit optimization. They cover separate workloads.

### End-to-end generation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/generation-dark.svg">
  <img alt="Median time for 12 generated tokens on SmolLM2-135M. Python 94.53 ms and Rust via pipes 94.01 ms." src="bench/generation-light.svg">
</picture>

**Effectively tied.** On a single familiar prompt, both adapters reproduced all 12 expected tokens on every run. The unmodified model diverged. Both arms used the same frozen FP16 model and Transformers generation loop on Apple MPS. The Rust arm also sent sparse corrections through a pipe. These results measure recall on that prompt and give no evidence of a general generation speedup.

[Protocol](bench/generation.md) · [Token IDs and timings](bench/generation.json)

### Native Rust generation on Metal

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/native/chart-dark.svg">
  <img alt="SmolLM2-135M in Rust. Uncorrected 44.33 ms, host selection 44.59 ms, Metal selection 44.34 ms for 12 tokens." src="bench/native/chart-light.svg">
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
| `tensors` feature | Read and write engramer-v1 safetensors bytes with an optional vocabulary fingerprint. |
| `compact-short` modifier | Combine with `ram-short` or `turso-short` to reduce eligible packed slots from 16 to 12 bytes. |
| `ram-short` feature | Prepare a short suffix index on a frozen RAM snapshot without adding dependencies. |
| `turso-short` feature | Choose direct or packed short suffix lookup per refreshed shard. Includes `turso-refresh`. |
| `turso-refresh` feature | Reuse immutable shards across updates from one Turso writer. Includes `turso`. |
| `turso` feature | Persist uniform counts in a separate Turso database and build a shared serving snapshot. Includes `parallel-apply`. |
| `parallel-apply` feature | Apply corrections to disjoint score rows using Rayon with any in-memory snapshot. |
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
one small update and 4,096 lookups took 0.492 ms in RAM, 0.669 ms with
Turso and 25.675 ms with SQLite. The Turso path serves reads from RAM.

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

- Use `generation::Processor::suffix` at every decode step or bind accepted canonical prompts with `Processor::first`. The latter keys corrections by the full padded input so repeated and reordered beams keep their own routes. Rejected prompts and longer prefixes receive no update. Pass a flat score buffer to `apply_batch` or scatter `corrections` on the device with `strength()`.
- Enable `disk` for a persistent writer. Create a database once with `disk::OnlineMemory::create`, then reopen with `open`. Each `update` commits counts, fitted rows and metadata together. Use one writer and separate readers. Keep static exports in a separate directory because `save_ssd` replaces the database file.
- Enable `tensors` to exchange prompt indexes with `PromptIndex::{to_safetensors,from_safetensors}` and gates with `ConfidenceGate::{to_json,from_json}`. Supply the original tokenizer fingerprint and encoder identifier.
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

MIT · [Rust license](LICENSE) · [Upstream license](LICENSE.upstream)

[Implementation history and SIMD decisions](.docs/001_runtime.md)
