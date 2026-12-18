"""Run from the repository root. See README for setup."""
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
from time import perf_counter
from xml.sax.saxutils import escape

import numpy as np
from engramer import EngramAdapter

bench = Path("bench")
results = bench / "results.json"


def chart(data, dark):
    bg, fg, dim, accent = (("#0d1117", "#f0f6fc", "#a3afbd", "#ff894d") if dark
                           else ("#ffffff", "#191919", "#666666", "#d14400"))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="336" viewBox="0 0 940 336" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" aria-label="Engramer CPU benchmark">',
           f'<rect width="940" height="336" fill="{bg}"/>']

    def text(x, y, content, color=fg, size=13, weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(content)}</text>')

    rounds = data["rounds"]
    text(20, 30, "Engramer   /   Sparse suffix memory", fg, 18, 600)
    text(20, 54, f'{data["cpu"]} · NumPy {data["numpy"]} · {data["fit_mode"]} · median of {len(rounds)} rounds', dim)
    for i, title in enumerate(["Fit   /   32,768 tokens", "Lookup   /   32,768 queries"]):
        y = 88 + 114*i
        text(20, y, title, fg, 14, 600)
        values = [1000*median(r[arm][i] for r in rounds) for arm in ("python","rust")]
        for j, label in enumerate(["Engramer · Python", "engramer-rs"]):
            pos = y + 29 + j*34
            w = 530*values[j]/max(values)
            text(20, pos, label)
            color = accent if j else "#3776AB"
            svg.append(f'<rect x="194" y="{pos-16}" width="{w:.2f}" height="22" rx="3" fill="{color}"/>')
            text(204+w, pos, f"{values[j]:.2f} ms")
            if j:
                text(290+w, pos, f"{values[0]/values[1]:.2f}×", accent, 13, 700)
    text(20, 320, "Shorter is faster · independent scales · ratios use Python time ÷ Rust time · raw samples in bench/results.json", dim, 12)
    svg.append("</svg>")
    (bench / ("chart-dark.svg" if dark else "chart-light.svg")).write_text("\n".join(svg)+"\n", encoding="utf8")


def measure():
    rng = random.Random(42)
    docs = [[rng.randrange(32 if i % 2 else 512) for _ in range(128)] for i in range(256)]
    queries = []
    for i in range(32768):
        doc = rng.choice(docs)
        end = rng.randrange(5,128)
        queries.append(doc[end-5:end] if i % 4 else [511]*5)
    blob = "".join(" ".join(map(str,row))+"\n" for row in docs+queries)
    binary = Path(os.getenv("CARGO_TARGET_DIR","target"))/"release/examples/measure"

    def rust():
        lines = subprocess.check_output([binary],input=blob,encoding="utf8").splitlines()
        fit,lookup,*stats = lines[0].split()
        rows = [{int(k):float(v) for k,v in (pair.split(":") for pair in line.split())}
                for line in lines[1:]]
        return [float(fit),float(lookup)],list(map(int,stats)),rows

    def python():
        start = perf_counter()
        mem = EngramAdapter.fit(docs,vocab_size=512)
        fit = perf_counter()-start
        start = perf_counter()
        total = sum(len(mem.lookup(q)) for q in queries)
        lookup = perf_counter()-start
        return [fit,lookup],[mem.num_contexts,mem.nnz,total],[mem.lookup(q) for q in queries]

    rounds = []
    error = 0
    for i in range(8):
        if i % 2:
            py,rs = python(),rust()
        else:
            rs,py = rust(),python()
        if py[1]!=rs[1] or len(rs[2])!=len(queries):
            raise ValueError((py[1],rs[1]))
        for a,b in zip(py[2],rs[2],strict=True):
            if a.keys()!=b.keys():
                raise ValueError((a,b))
            for key,value in a.items():
                diff = abs(value-b[key])
                if not diff <= 1e-6:
                    raise ValueError((a,b))
                error=max(error,diff)
        if i:
            rounds.append({"python":py[0],"rust":rs[0]})
    return dict(cpu=sys.argv[1],fit_mode=subprocess.check_output([binary,"--mode"],encoding="utf8").strip(),python=platform.python_version(),numpy=np.__version__,
                rustc=subprocess.check_output(["rustc","-V"],encoding="utf8").strip(),
                contexts=py[1][0],nnz=py[1][1],returned=py[1][2],max_abs_error=error,
                units=["fit_seconds","lookup_seconds"],rounds=rounds)


if __name__=="__main__":
    if sys.argv[1]!="--render":
        results.write_text(json.dumps(measure(),indent=2)+"\n",encoding="utf8")
    for dark in (False,True):
        chart(json.loads(results.read_text(encoding="utf8")),dark)
