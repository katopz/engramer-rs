"""Render generation.json using only Python's standard library."""
import json
from statistics import median
from pathlib import Path

bench = Path(__file__).parent

def measurements(path, arms):
    data = json.loads((bench / path).read_text(encoding="utf8"))
    rounds = data["round_seconds"]
    if len(rounds) != 7:
        raise ValueError("Expected seven measured rounds")
    values = []
    for arm in arms:
        times = [r[arm] for r in rounds]
        if min(times) <= 0 or median(times) != data["median_seconds"][arm]:
            raise ValueError(f"Invalid timing for {arm}")
        values.append(1000 * median(times))
    return values


def render(theme, bg, fg, muted, accent, *, native=False):
    if native:
        labels = ("Base model", "Host selection", "Metal selection")
        values = measurements("native/results.json", ("base", "host", "metal"))
        title = "Native Rust generation"
        platform = "Candle Metal FP16"
        order = "rotated"
        note = "Only the two corrected paths reproduced all 12 expected tokens. Both ran in process with the same frozen model."
        source = "native/results.json"
        stem = "native/chart"
    else:
        labels = ("Python adapter", "Rust adapter via IPC")
        values = measurements("generation.json", ("python", "rust"))
        title = "End-to-end generation"
        platform = "MPS FP16"
        order = "alternating"
        note = "Both adapters reproduced all 12 expected tokens. Both used the same Python generation loop and frozen GPU model."
        source = "generation.json"
        stem = "generation"
    height = 154 + len(labels) * 38
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="940" height="{height}" viewBox="0 0 940 {height}" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" aria-label="{title}"><rect width="940" height="{height}" fill="{bg}"/>']

    def text(x, y, title, color=fg, size=13, weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{title}</text>')

    text(20, 30, f"SmolLM2-135M   /   {title}", fg, 18, 600)
    text(20, 54, f"Apple M3 Max · {platform} · 12 greedy tokens · batch 1 · median of 7 {order} rounds", muted)
    text(20, 86, "Generation time in milliseconds · shorter is faster", fg, 14, 600)
    for i, label in enumerate(labels):
        y = 116 + i * 38
        w = 560 * values[i] / max(values)
        color = muted if native and i == 0 else (accent if i == len(labels)-1 else "#3776AB")
        text(20, y, label)
        svg.append(f'<rect x="194" y="{y-16}" width="{w:.2f}" height="22" rx="3" fill="{color}"/>')
        text(round(204+w, 2), y, f"{values[i]:.2f} ms")
    text(20, height-35, note, muted, 12)
    text(20, height-16, f"Includes prefill, decoding and synchronization. Excludes loading and fitting. Raw samples in bench/{source}.", muted, 12)
    svg.append("</svg>")
    (bench / f"{stem}-{theme}.svg").write_text("\n".join(svg)+"\n", encoding="utf8")


for native in (False, True):
    render("light", "#ffffff", "#191919", "#666666", "#d14400", native=native)
    render("dark", "#0d1117", "#f0f6fc", "#a3afbd", "#ff894d", native=native)
