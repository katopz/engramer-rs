"""Compare prebuilt examples/measure binaries using identical --exact output.

uv run --no-project python bench/fit_ab.py base=target/base/release/examples/measure \
    trial=target/trial/release/examples/measure > results.json

The first arm is the reference. Each invocation times only fit and lookup
inside Rust. The additional exact output is produced outside the timers.
"""
import argparse
import json
import math
from pathlib import Path
import platform
import random
from statistics import median
import subprocess


def fixture():
    # Match compare.py, without importing NumPy or the Python adapter.
    rng = random.Random(42)
    docs = [[rng.randrange(32 if i % 2 else 512) for _ in range(128)]
            for i in range(256)]
    queries = []
    for i in range(32768):
        doc = rng.choice(docs)
        end = rng.randrange(5, 128)
        queries.append(doc[end - 5:end] if i % 4 else [511] * 5)
    blob = "".join(" ".join(map(str, row)) + "\n" for row in docs + queries)
    suffixes = sum(len(doc) - order for doc in docs for order in range(2, 6))
    return blob.encode("ascii"), len(queries), suffixes


def measure(binary, blob, queries, suffixes):
    out = subprocess.check_output([str(binary), "--exact"], input=blob, timeout=1800)
    header, _, rows = out.partition(b"\n")
    fit, lookup, contexts, nnz, returned = header.split()
    times = [float(fit), float(lookup)]
    counts = [int(contexts), int(nnz), int(returned)]
    if not all(math.isfinite(t) and t > 0 for t in times) or min(counts) <= 0:
        raise ValueError(f"{binary}: invalid header {header!r}")
    if rows.count(b"\n") != queries + suffixes or not rows.endswith(b"\n"):
        raise ValueError(f"{binary}: expected {queries} queries and {suffixes} suffixes")
    return times, counts, rows


def check_reference(rows, queries, returned):
    """Reject incomplete or decimal-float output even if every binary agrees."""
    total = 0
    for i, row in enumerate(rows.splitlines()):
        pairs = row.split()
        if i < queries:
            total += len(pairs)
        for pair in pairs:
            token, bits = pair.split(b":")
            if not (0 <= int(token) < 512 and 0 <= int(bits) <= 0xffffffff):
                raise ValueError(f"invalid token or bits in row {i}: {pair!r}")
    if total != returned or not rows[rows.rfind(b"\n", 0, -1) + 1:].strip():
        raise ValueError("incomplete query or suffix output")


def order(names, i):
    # Rotate positions in each block and reverse direction between blocks.
    # Even a partial final block uses each arm at most once per position.
    block, offset = divmod(i, len(names))
    seq = names[::-1] if block % 2 else names
    return seq[offset:] + seq[:offset]


def summarize(samples, baseline, name, col):
    values = [r[name][col] for r in samples]
    paired = [r[baseline][col] / r[name][col] for r in samples]
    center = median(values)
    return dict(median_seconds=center, min_seconds=min(values), max_seconds=max(values),
                mad_seconds=median(abs(x - center) for x in values),
                median_paired_speedup=median(paired),
                faster_than_reference_rounds=sum(x > 1 for x in paired))


def run(arms, rounds):
    names = list(arms)
    baseline = names[0]
    blob, queries, suffixes = fixture()
    samples = []
    reference = None
    for i in range(-1, rounds):
        sample = {}
        for name in (names if i < 0 else order(names, i)):
            times, counts, rows = measure(arms[name], blob, queries, suffixes)
            if reference is None:
                check_reference(rows, queries, counts[2])
                reference, expected = rows, counts
            if counts != expected:
                raise ValueError(f"{name} round {i}: {counts} != {expected}")
            if rows != reference:
                for j, (a, b) in enumerate(zip(reference.splitlines(), rows.splitlines())):
                    if a != b:
                        raise ValueError(f"{name} round {i} row {j}: {a[:120]!r} != {b[:120]!r}")
                raise ValueError(f"{name} round {i}: row separators differ")
            sample[name] = times
        if i >= 0:
            samples.append(sample)
    units = ["fit", "lookup"]
    stats = {name: {metric: summarize(samples, baseline, name, col)
                    for col, metric in enumerate(units)} for name in names}
    return dict(reference=baseline, platform=platform.platform(), python=platform.python_version(),
                fixture_seed=42, contexts=expected[0], nnz=expected[1], returned=expected[2],
                query_rows=queries, suffix_occurrences=suffixes, bit_parity=True,
                warmup_rounds=1, units=["fit_seconds", "lookup_seconds"],
                order=[list(sample) for sample in samples], rounds=samples, stats=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("arms", nargs="+", metavar="NAME=PATH")
    args = parser.parse_args()
    if args.rounds < 1 or len(args.arms) < 2:
        parser.error("need positive rounds and at least two arms")
    arms = {}
    for arg in args.arms:
        name, _, path = arg.partition("=")
        if not name or name in arms or not Path(path).is_file():
            parser.error(f"expected unique NAME=PATH to a binary, got {arg!r}")
        arms[name] = Path(path).resolve()
    print(json.dumps(run(arms, args.rounds), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
