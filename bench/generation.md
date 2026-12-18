# Frozen language model generation

The test builds two independent memories from the same tokenized sentence.
The base model must fail to reproduce its continuation. Both corrected arms
must generate the exact next 12 tokens on every invocation. This tests recall
on one familiar prompt only.

Both arms run frozen [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)
in FP16 on Apple MPS, using Transformers greedy generation with a KV cache,
batch size one, the upstream logits processor and strength 3. Python uses
EngramAdapter directly. The Rust arm uses a persistent lookup subprocess
that returns sparse corrections over text pipes. End-to-end times include
the model, the common Python token loop, GPU synchronization and any IPC.
They exclude setup, fitting and model load. One warm-up pair precedes
seven alternating-order pairs. Each timer includes prefill and generation.

From the repository root, set PYTHONPATH to the same upstream source as
in [the CPU comparison](README.md).

```sh
cargo build --release --example generate
uv run --no-project --python 3.12 --with torch==2.16.0 --with transformers==4.57.6 python bench/generation.py
```

Use `--smoke` for a single correctness pass without timing.
Use `--local-snapshot PATH` with a local copy of the linked revision.

## Measured run

The median difference was under 1%. Treat this as a tie for the tested
workload. The model and Python loop are common to both arms. This comparison
cannot isolate lookup speed or predict fully native decoding performance.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="generation-dark.svg">
  <img alt="Median time for 12 tokens on MPS, Python 94.53 ms and Rust via IPC 94.01 ms" src="generation-light.svg">
</picture>

[Raw samples](generation.json) include both continuations as token IDs.
Regenerate both SVGs with `python3 bench/generation_chart.py`.

Apple M3 Max, 36 of 64 GB available, CPU load 22%, no heavy contenders at
launch. Commit limit unavailable.

```text
PROVENANCE: power=AC Power load=3.84 swap=500.19M canary=skipped powermode=2(high) ane=ok
```
