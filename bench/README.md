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

Measured on Apple M3 Max with 37 of 64 GB free, no heavy contenders at
launch, CPU load 18%. Commit limit unavailable.

```text
PROVENANCE: power=AC Power load=3.03 swap=500.19M canary=skipped powermode=2(high) ane=ok
```
