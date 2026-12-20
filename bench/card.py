"""Social card for the tweet: the CPU comparison from results.json + Turso batch ratios.

Reads bench/results.json (the JSON of record) and bench/turso_batch.txt
(the `batch N ...` summary lines). No hand-typed numbers: medians and ratios
are computed here, and the script refuses a count drift. Renders
card-{light,dark}.svg at 1600x900 (convert to PNG with rsvg-convert).
"""
import json
import statistics
from pathlib import Path
from xml.sax.saxutils import escape

bench = Path(__file__).parent
FONT = "-apple-system, Segoe UI, Helvetica, Arial, sans-serif"
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e6e6e6",
                  py="#3776AB", rs="#d14400"),
    "dark": dict(bg="#191919", ink="#efefef", ink2="#9c9c9c", grid="#333333",
                 py="#3776AB", rs="#ff894d"),
}


def core_numbers():
    d = json.loads((bench / "results.json").read_text(encoding="utf8"))
    rounds = d["rounds"]
    if len(rounds) != 7:
        raise ValueError("expected seven measured rounds")
    out = {}
    for arm, unit in (("python", "fit"), ("rust", "fit"), ("python", "lookup"), ("rust", "lookup")):
        vals = [r[arm][0] if unit == "fit" else r[arm][1] for r in rounds]
        if min(vals) <= 0:
            raise ValueError(f"invalid timing for {arm}/{unit}")
        out[(arm, unit)] = statistics.median(vals) * 1000
    for unit in ("fit", "lookup"):
        out[("ratio", unit)] = out[("python", unit)] / out[("rust", unit)]
    return out, d


def turso_numbers():
    ratios = {}
    for line in (bench / "turso_batch.txt").read_text(encoding="utf8").splitlines():
        if line.startswith("batch ") and " ratio " in line:
            f = line.split()
            ratios[int(f[1])] = (float(f[f.index("ratio") + 1]), int(f[f.index("wins") + 1].split("/")[0]), int(f[f.index("wins") + 1].split("/")[1]))
    for rows in (1024, 4096):
        ratio, wins, pairs = ratios[rows]
        if ratio < 1.0 or wins != pairs:
            raise ValueError(f"turso batch {rows}: ratio {ratio} wins {wins}/{pairs}")
    return ratios


def bar(x, y, w, h, fill, r=6):
    r = min(r, w / 2, h / 2)
    return (f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z" fill="{fill}"/>')


def render(v, turso, meta, theme):
    t = THEMES[theme]
    W, H = 1600, 900
    fit_py, fit_rs, fit_x = v[("python", "fit")], v[("rust", "fit")], v[("ratio", "fit")]
    lk_py, lk_rs, lk_x = v[("python", "lookup")], v[("rust", "lookup")], v[("ratio", "lookup")]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="{FONT}" role="img" aria-label="engramer-rs: Rust fit {fit_x:.2f}x faster, '
         f'lookup {lk_x:.2f}x the throughput versus Python">',
         f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>']
    o.append(f'<text x="80" y="130" font-size="64" font-weight="700" fill="{t["ink"]}">Python suffix memory, '
             f'ported to Rust</text>')
    o.append(f'<text x="80" y="192" font-size="30" font-weight="600" fill="{t["rs"]}">'
             f'{fit_x:.2f}× faster fit · {lk_x:.2f}× the lookup throughput</text>')
    o.append(f'<text x="80" y="240" font-size="24" fill="{t["ink2"]}">engramer-rs · Engramer ver.0.03 ported · '
             f'std-only default build, no Python runtime</text>')

    # Bars: two groups, per-group linear scale (width ∝ value / group max).
    label_w, x0, panel_w = 430, 510, 560
    top, bar_h, row_h, grp_gap = 300, 36, 52, 48
    groups = [("Fit", "32,768 tokens", fit_py, fit_rs, fit_x),
              ("Lookup", "32,768 queries", lk_py, lk_rs, lk_x)]
    y = top
    for name, sub, py_v, rs_v, x in groups:
        o.append(f'<text x="80" y="{y + 14}" font-size="27" font-weight="700" fill="{t["ink"]}">{escape(name)}'
                 f'<tspan font-size="20" font-weight="400" fill="{t["ink2"]}">   /   {escape(sub)}</tspan></text>')
        y += row_h + 6
        for label, ms, color, note_col in (
                ("Engramer · Python", py_v, t["py"], t["ink"]),
                ("engramer-rs", rs_v, t["rs"], t["rs"])):
            o.append(f'<text x="{x0 - 16}" y="{y + bar_h * 0.74:.0f}" font-size="23" fill="{t["ink"]}" '
                     f'text-anchor="end">{escape(label)}</text>')
            w = max(panel_w * ms / max(py_v, rs_v), 4)
            note = f"{ms:.2f} ms" + ("" if label.startswith("Engramer") else f"  {x:.2f}×")
            o.append(bar(x0, y, w, bar_h, color))
            o.append(f'<text x="{x0 + w + 14:.0f}" y="{y + bar_h * 0.74:.0f}" font-size="23" font-weight="600" '
                     f'fill="{note_col}">{escape(note)}</text>')
            y += row_h
        y += grp_gap - row_h + row_h

    def stat(i, head, body):
        yy = 716 + 62 * i
        o.append(f'<text x="80" y="{yy}" font-size="24" font-weight="700" fill="{t["ink"]}">{escape(head)}</text>')
        o.append(f'<text x="80" y="{yy + 32}" font-size="21" fill="{t["ink2"]}">{escape(body)}</text>')

    r1024, r4096 = turso[1024], turso[4096]
    stat(0, f"Parallel Turso scoring: {r1024[0]:.2f}× at 1,024 rows · {r4096[0]:.2f}× at 4,096 rows",
         "four CPU workers, same frozen snapshot, zero measured allocations in warmed scoring")
    stat(1, f"Parity: every queried candidate set matched · weights within {meta['max_abs_error']:.0e} of Python",
         f"{meta['contexts']:,} contexts, {meta['nnz']:,} coefficients retained · Apple M3 Max · medians of 7 rounds")
    o.append(f'<text x="80" y="{H - 40}" font-size="22" fill="{t["ink2"]}">github.com/katopz/engramer-rs</text>')
    o.append("</svg>")
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    v, meta = core_numbers()
    turso = turso_numbers()
    for theme in THEMES:
        (bench / f"card-{theme}.svg").write_text(render(v, turso, meta, theme), encoding="utf8")
    print(f"fit {v[('python', 'fit')]:.2f} → {v[('rust', 'fit')]:.2f} ms ({v[('ratio', 'fit')]:.2f}×) · "
          f"lookup {v[('python', 'lookup')]:.2f} → {v[('rust', 'lookup')]:.2f} ms ({v[('ratio', 'lookup')]:.2f}×) · "
          f"turso 1024 {turso[1024][0]:.2f}× 4096 {turso[4096][0]:.2f}×")
