"""Render generation.json using only Python's standard library."""
import json
from pathlib import Path

bench = Path(__file__).parent
data = json.loads((bench / "generation.json").read_text(encoding="utf8"))
values = [1000 * data["median_seconds"][arm] for arm in ("python", "rust")]


def render(theme, bg, fg, muted, accent):
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="940" height="230" viewBox="0 0 940 230" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" aria-label="End-to-end MPS generation time"><rect width="940" height="230" fill="{bg}"/>']

    def text(x, y, title, color=fg, size=13, weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{title}</text>')

    text(20, 30, "SmolLM2-135M   /   End-to-end generation", fg, 18, 600)
    text(20, 54, "Apple M3 Max · MPS FP16 · 12 greedy tokens · batch 1 · median of 7 alternating rounds", muted)
    text(20, 86, "Generation time in milliseconds · shorter is faster", fg, 14, 600)
    for i, label in enumerate(("Python adapter", "Rust adapter via IPC")):
        y = 116 + i * 38
        w = 560 * values[i] / max(values)
        color = accent if i else "#3776AB"
        text(20, y, label)
        svg.append(f'<rect x="194" y="{y-16}" width="{w:.2f}" height="22" rx="3" fill="{color}"/>')
        text(round(204+w, 2), y, f"{values[i]:.2f} ms")
    text(20, 195, "Both adapters reproduced all 12 expected tokens. Both used the same Python generation loop and frozen GPU model.", muted, 12)
    text(20, 214, "Includes prefill, decoding and synchronization. Excludes loading and fitting. Raw samples in bench/generation.json.", muted, 12)
    svg.append("</svg>")
    (bench / f"generation-{theme}.svg").write_text("\n".join(svg)+"\n", encoding="utf8")


render("light", "#ffffff", "#191919", "#666666", "#d14400")
render("dark", "#0d1117", "#f0f6fc", "#a3afbd", "#ff894d")
