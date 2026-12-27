"""python figures.py : draw every README image from the numbers in results/ (light and dark versions)."""
import json, os

T = json.load(open("results/training.json")); W = json.load(open("results/waveforms.json")); N = json.load(open("results/noise.json"))
THEMES = {
    "light": dict(ink="#1b1b1b", soft="#5c5c5c", line="#dedede", ghost="#9a9a9a", me="#e4472b", model="#2f55e6", bar="#c9d3fb", bg="#ffffff"),
    "dark": dict(ink="#f0f0f0", soft="#a8a8a8", line="#333a44", ghost="#7d8590", me="#f0583e", model="#5c7df5", bar="#26346f", bg="#0d1117"),
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"


def text(x, y, s, fill, size=17, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def curve(points, color, width=2.5, extra=""):
    d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" {extra}/>'


def dot(x, y, color, c, r=5):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{c["bg"]}" stroke-width="2"/>'


def waves(c):
    o = []
    for row, (key, name, color) in enumerate((("me", "My real voice", c["me"]), ("model", "Cloned voice", c["model"]))):
        y = 95 + row * 150; o.append(text(0, y - 62, name, color, 19, weight=600))
        peaks = [p for phrase in W[key] for p in phrase + [0, 0]][:-2]; step = 880 / len(peaks)
        for i, p in enumerate(peaks):
            if p: o.append(f'<rect x="{i * step:.1f}" y="{y - p * .46:.1f}" width="{step * .62:.1f}" height="{p * .92:.1f}" rx="{step * .3:.1f}" fill="{color}"/>')
    return 300, o


def clips(c):
    o, total = [], sum(s for _, s in W["clips"])
    recs = sorted({r for r, _ in W["clips"]})
    longest = max(sum(s for q, s in W["clips"] if q == r) for r in recs)
    for i, r in enumerate(recs):
        x, y = 130, 14 + i * 50; L = [s for q, s in W["clips"] if q == r]
        o.append(text(0, y + 23, f"Recording {r}", c["ink"]))
        for s in L:
            w = s / longest * 660; o.append(f'<rect x="{x:.1f}" y="{y}" width="{w - 2:.1f}" height="34" rx="4" fill="{c["me"]}"/>'); x += w
        o.append(text(x + 10, y + 23, f"{sum(L) / 60:.1f} min", c["soft"], 16))
    return 14 + len(recs) * 50, o


def layers(c):
    o, x = [], 0
    for name, n, width in (("Language model", 28, "2,048 wide"), ("Residual model", 8, "2,048 wide"), ("Diffusion transformer", 12, "1,024 wide")):
        start = x
        for _ in range(n):
            o.append(f'<rect x="{x:.1f}" y="0" width="14" height="130" rx="4" fill="{c["bar"]}"/>')
            o += [f'<circle cx="{x + 7:.1f}" cy="{23 + k * 28}" r="4.5" fill="{c["me"]}"/>' for k in range(4)]
            x += 17
        o += [text(start, 160, name if n != 8 else "Residual", c["ink"], 17, weight=600), text(start, 183, f"{n} layers", c["soft"], 16)]
        x += 30
    return 192, o


def adapter(c):
    lanes = range(-3, 4); o = []
    frozen = lambda n: f"M150 {130 + n * 6} C216 {130 + n * 6} 236 {74 + n * 13} 330 {74 + n * 13} H470 C560 {74 + n * 13} 570 {130 + n * 5} 660 130"
    mine = lambda n: (f"M150 {130 + n * 6} C206 {130 + n * 6} 216 {226 + n * 13} 318 {226 + n * 13} C366 {226 + n * 13} 370 {226 + n * 1.6} 400 {226 + n * 1.6} "
                      f"C430 {226 + n * 1.6} 434 {226 + n * 13} 482 {226 + n * 13} C566 {226 + n * 13} 570 {130 + n * 5} 660 130")
    o += [f'<path d="{p(n)}" fill="none" stroke="{c["line"]}" stroke-width="1.5"/>' for p in (frozen, mine) for n in lanes]
    for p, color, sec in ((frozen, c["ghost"], 3.4), (mine, c["me"], 3.0)):
        for i, n in enumerate(lanes):
            o.append(f'<circle r="4.5" fill="{color}"><animateMotion dur="{sec}s" begin="{-i * .43:.2f}s" repeatCount="indefinite" path="{p(n)}"/></circle>')
    o.append(f'<rect x="330" y="14" width="140" height="120" rx="6" fill="{c["model"]}"/>')
    o += [f'<rect x="{x}" y="176" width="6" height="100" rx="3" fill="{c["me"]}"/>' for x in (315, 479)]
    o += [f'<circle cx="674" cy="130" r="15" fill="{c["bg"]}" stroke="{c["ink"]}" stroke-width="2"/><path d="M667 130H681M674 123V137M690 130H724" stroke="{c["ink"]}" stroke-width="2"/>']
    o += [text(400, 70, "W", "#ffffff", 24, "middle", 600), text(400, 98, "frozen", "#ffffff", 16, "middle"), text(136, 136, "in", c["ink"], 19, "end", 600), text(734, 136, "out", c["ink"], 19, weight=600),
          text(318, 302, "A", c["me"], 20, "middle", 600), text(482, 302, "B", c["me"], 20, "middle", 600), text(400, 262, "32 wide", c["soft"], 16, "middle")]
    return 312, o


def training(c):
    L, R = 50, 735; x = lambda s: L + s / 1200 * (R - L); o = []
    y = lambda v: 40 + (1.0 - v) / .22 * 210
    o.append(text(0, 16, "Loss", c["ink"], 18, weight=600))
    for v in (1.0, .9, .8): o += [f'<path d="M{L} {y(v):.1f}H{R}" stroke="{c["line"]}"/>', text(L - 10, y(v) + 5, f"{v:.1f}", c["soft"], 15, "end")]
    m = lambda v: 330 + (.66 - v) / .12 * 120
    o.append(text(0, 306, "Voice match", c["ink"], 18, weight=600))
    for v in (.65, .55): o += [f'<path d="M{L} {m(v):.1f}H{R}" stroke="{c["line"]}"/>', text(L - 10, m(v) + 5, f"{v:.2f}", c["soft"], 15, "end")]
    o.append(f'<path d="M{x(1000):.1f} 30V450" stroke="{c["ink"]}" stroke-width="1.5" stroke-dasharray="3 5"/>'); o.append(text(x(1000), 20, "kept: step 1,000", c["ink"], 16, "middle", 600))
    o.append(curve([(x(s), y(v)) for s, v in T["train"]], c["ghost"], 2)); o.append(curve([(x(s), y(v)) for s, v in T["val"]], c["model"], 3))
    o += [dot(x(s), y(v), c["model"], c, 4.5) for s, v in T["val"]]
    o += [text(R + 12, y(T["val"][-1][1]) + 2, "Clips it", c["model"], 16, weight=600), text(R + 12, y(T["val"][-1][1]) + 21, "never heard", c["model"], 16, weight=600), text(R + 12, y(T["train"][-1][1]) + 5, "Training clips", c["soft"], 16, weight=600)]
    o.append(f'<path d="M{L} {m(.62):.1f}H{R}" stroke="{c["me"]}" stroke-width="2" stroke-dasharray="7 6"/>')
    o += [curve([(x(s), m(v)) for s, v in T["match"]], c["model"], 3)] + [dot(x(s), m(v), c["model"], c, 5.5) for s, v in T["match"]]
    o += [text(R + 12, m(.633) - 5, "Cloned voice", c["model"], 16, weight=600), text(R + 12, m(.62) + 16, "My real clips", c["me"], 16, weight=600)]
    for s in range(0, 1201, 200): o.append(text(x(s), 474, f"{s:,}", c["soft"], 15, "middle"))
    o.append(text((L + R) / 2, 500, "Training step", c["soft"], 16, "middle"))
    return 510, o


def noise(c):
    L, R = 50, 720; x = lambda s: L + 20 + (s - 200) / 1000 * (R - L - 20); y = lambda v: 45 + (-10 - v) / 35 * 230; o = [text(0, 18, "Background noise in one test line, dB (lower is cleaner)", c["ink"], 18, weight=600)]
    for v in (-10, -20, -30, -40): o += [f'<path d="M{L} {y(v):.1f}H{R}" stroke="{c["line"]}"/>', text(L - 10, y(v) + 5, f"{v}".replace("-", "−"), c["soft"], 15, "end")]
    for run, name, color, dy in (("mine2", "Run 1", c["ghost"], -8), ("mine3", "Run 2, more audio", c["ghost"], 8), ("mine4", "Run 3, cleaned", c["model"], 5)):
        P = [(x(s), y(N[f"{run}/step_{s:07d}"]["short_1"])) for s in range(200, 1201, 200) if f"{run}/step_{s:07d}" in N]
        o += [curve(P, color, 3, 'stroke-dasharray="2 7"' if run == "mine2" else "")] + [dot(a, b, color, c) for a, b in P]
        o.append(text(P[-1][0] + 14, P[-1][1] + dy, name, c["model"] if run == "mine4" else c["soft"], 16, weight=600))
    for s in range(200, 1201, 200): o.append(text(x(s), 300, f"{s:,}", c["soft"], 15, "middle"))
    o.append(text((L + R) / 2, 326, "Training step", c["soft"], 16, "middle"))
    return 336, o


if __name__ == "__main__":
    os.makedirs("images", exist_ok=True)
    for f in (waves, clips, layers, adapter, training, noise):
        for theme, c in THEMES.items():
            h, o = f(c)
            open(f"images/{f.__name__}-{theme}.svg", "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-4 -4 888 {h + 8}" font-family="{FONT}">' + "".join(o) + "</svg>")
