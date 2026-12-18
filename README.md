# engramer-rs

Learn sparse next-token corrections from token IDs, then add them to a model's scores. This Rust port of [Engramer ver.0.02](https://github.com/Summer110622/Engramer/tree/5fa9ef421521936881c7a5ce3aa2789ae7b97ec2) needs no Python runtime. The default build uses only the standard library.

## Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/chart-dark.svg">
  <img alt="Apple M3 Max. Python and Rust median fit times 63.81 and 30.16 ms. Lookup 29.24 and 1.73 ms." src="bench/chart-light.svg">
</picture>

On an Apple M3 Max, Rust fit the memory **2.12× faster** and delivered **16.91× the lookup throughput** on 32,768 synthetic tokens and 32,768 queries. The lookup comparison includes Python building a dictionary and Rust borrowing a slice. It measures the public APIs. Tokenization, model execution and generation are outside the timers.

Across seven measured pairs, both implementations retained 108,365 contexts and 121,820 coefficients. All queried candidate sets matched. Maximum absolute weight difference after decimal output was below 2 × 10⁻⁷.

[Reproduce the comparison](bench/README.md) · [Raw timings](bench/results.json) · [Research and distillation](.research/001_Engramer.md)

## Use it

```sh
cargo add --git https://github.com/katopz/engramer-rs --branch develop engramer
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
| `disk` feature | Write static SQLite snapshots and query them through `disk::SsdMemory`. Token-only writes omit the tokenizer hash. |
| `lora` feature | Fit reduced-rank ridge factors from calibration matrices and compute intermediate hidden-state deltas. |

The host supplies tokenization, Unicode normalization, encoder and model execution, generation hooks and PEFT packaging. Live SQLite updates and Python prompt-index persistence are outside this port. The CPU comparison covers uniform fitting and lookup only.

## Verify

```sh
cargo test --all-features
cargo clippy --all-features --all-targets -- -D warnings
```

Run [bench/exchange.py](bench/exchange.py) in the benchmark environment to check static SQLite and safetensors exchange in both directions.

MIT · [Rust license](LICENSE) · [Upstream license](LICENSE.upstream)
