# Native Metal generation

[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) runs with Candle 0.11.1 on Metal device 0, FP16 weights, FP32 output logits, greedy selection and a fresh KV cache for every call. This standalone crate keeps GPU dependencies out of the library. No Python interpreter, subprocess or tokenizer participates in decoding.

| Path | What happens after the forward pass | Median for 12 tokens |
|---|---|---:|
| Base | Metal argmax without memory | 43.83 ms |
| Host | Read 49,152 logits, apply sparse corrections in Rust, select on CPU | 44.84 ms |
| Metal | Upload the sparse row, add by index on Metal, read the winning token | 44.29 ms |

The seven-token prompt and 22-token document are fixed by [the preparation script](../prepare_native.py). The two corrected paths use the same in-memory suffix lookup, orders 2 through 5, L1 penalty 0.05 and strength 3. Both must reproduce all 12 reference IDs from [the Python experiment](../generation.json) every time. The base must stay stable and miss the continuation. This tests recall of a known sentence.

One warmup per path precedes seven measured rounds. Start with base, Metal, host and rotate left once per round including after warmup. Each timer includes cache cloning, prefill, incremental forward passes, selection, transfers and final synchronization. Model loading, memory fitting, rotary table initialization and output validation are outside the timer.

Re-measured 2026-12-20 at the ver.0.03 pin (dbb9cd1). The [predeclared rule](https://github.com/katopz/engramer-rs/blob/3a5c6d7/.issues/001_native.md) requires 5% lower median time and at least six paired wins. Metal was 1.2% lower and won 4/7. Neither path qualifies. Both remain benchmark choices. The base produces different IDs and serves as a control.

## Reproduce on Apple Silicon

From the repository root with Rust, uv, curl and Metal available, use a new directory for the checkpoint. The preparation step verifies the pinned files before constructing the token fixture. Run on a quiet machine connected to AC power.

```sh
model_dir=$(mktemp -d)
uv run bench/prepare_native.py "$model_dir"
cargo run --release --locked --manifest-path bench/native/Cargo.toml -- "$model_dir"
```

The binary prints JSON only after validation. Save a fresh report to bench/native/results.json and run `python3 bench/generation_chart.py` to regenerate the charts. The measured host was an Apple M3 Max with 41 of 64 GB free, load 4.22 at the preflight gate, no heavy contenders. Commit limit unavailable.

```text
PROVENANCE: power=AC Power load=4.22 swap=452.19M canary=skipped powermode=2(high) ane=ok
```

Native benchmark 45ea68f closed the follow-up. Both corrected paths matched every reference token. Neither met the selection threshold.
