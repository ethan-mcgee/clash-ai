"""Draws the README's results chart, docs/assets/results-{light,dark}.svg.

    python scripts/readme_chart.py

The numbers are the exit tests' scores on the same 2,000 held-out games (docs/PLAN.md, M3): Piggies
EQ against the 20 most played held-out decks, 50 seeds from each seat, every model sampling at card
0.7 and tile 0.3. Add a model to MODELS when its exit test is in.
"""
from __future__ import annotations

from pathlib import Path

# (name, against the held-out pilot, against ppo4 piloting; None where not measured)
MODELS = [
    ("generalist-v3", 56.1, None),
    ("ppo3", 84.6, None),
    ("ppo5", 93.2, 46.4),
    ("ppo6", 93.8, 49.4),
    ("ppo7", 96.3, 60.9),
]
SERIES = [
    ("Held-out pilot", "the first imitation model pilots the decks"),
    ("Strong pilot", "ppo4 pilots the decks; no run trains against it"),
]
THEMES = {
    "light": {"text": "#191919", "muted": "#666666", "grid": "#e3e3e3", "axis": "#bdbdbd",
              "surface": "#ffffff", "series": ["#257de0", "#f47230"]},
    "dark": {"text": "#e6edf3", "muted": "#9198a1", "grid": "#30363d", "axis": "#4a525c",
             "surface": "#0d1117", "series": ["#338ced", "#e76624"]},
}
W, H = 880, 430
LEFT, RIGHT, TOP, BOTTOM = 64, 200, 112, 56
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def x_at(i: int) -> float:
    span = W - LEFT - RIGHT
    return LEFT + 24 + i * (span - 48) / (len(MODELS) - 1)


def y_at(v: float) -> float:
    return TOP + (H - TOP - BOTTOM) * (1 - v / 100)


def text(x, y, s, *, size=13, fill, anchor="start", weight=400) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')


def draw(theme: dict) -> str:
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="{FONT}" role="img" '
           f'aria-label="Piggies EQ score on 20 held-out decks by model: '
           + ", ".join(f"{m} {a}%" + (f" and {b}% against ppo4" if b else "")
                       for m, a, b in MODELS) + '">']
    out.append(text(0, 22, "Piggies EQ's score on 20 decks it never trained against",
                    size=18, fill=theme["text"], weight=600))
    out.append(text(0, 44, "2,000 games per point, the same seeds for every model. "
                    "Each model starts from the one before it.", fill=theme["muted"]))
    # Legend
    lx = 0
    for (name, note), color in zip(SERIES, theme["series"]):
        out.append(f'<line x1="{lx}" y1="74" x2="{lx + 22}" y2="74" stroke="{color}" '
                   f'stroke-width="2.5" stroke-linecap="round"/>')
        out.append(f'<circle cx="{lx + 11}" cy="74" r="4.5" fill="{color}" '
                   f'stroke="{theme["surface"]}" stroke-width="2"/>')
        out.append(text(lx + 30, 78, f"<tspan font-weight=\"600\" fill=\"{theme['text']}\">"
                        f"{name}</tspan>: {note}", fill=theme["muted"]))
        lx += 420
    # Grid and y axis
    for v in (0, 25, 50, 75, 100):
        y = y_at(v)
        stroke = theme["axis"] if v == 0 else theme["grid"]
        out.append(f'<line x1="{LEFT}" y1="{y:.1f}" x2="{W - RIGHT + 16}" y2="{y:.1f}" '
                   f'stroke="{stroke}" stroke-width="1"/>')
        out.append(text(LEFT - 10, y + 4, f"{v}%", size=12, fill=theme["muted"], anchor="end"))
    # X labels
    for i, (name, _, _) in enumerate(MODELS):
        out.append(text(x_at(i), H - BOTTOM + 24, name, fill=theme["text"], anchor="middle",
                        weight=600 if i == len(MODELS) - 1 else 400))
    # Series
    for s, color in enumerate(theme["series"]):
        pts = [(x_at(i), y_at(m[1 + s]), m[1 + s]) for i, m in enumerate(MODELS)
               if m[1 + s] is not None]
        path = " ".join(f"{'M' if k == 0 else 'L'}{x:.1f},{y:.1f}" for k, (x, y, _) in
                        enumerate(pts))
        out.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.5" '
                   f'stroke-linejoin="round" stroke-linecap="round"/>')
        for x, y, _ in pts:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" '
                       f'stroke="{theme["surface"]}" stroke-width="2"/>')
        # Values at the first and last point; the series' name at its end
        (x0, y0, v0), (x1, y1, v1) = pts[0], pts[-1]
        out.append(text(x0, y0 + (20 if s == 0 else -12), f"{v0}%", size=12,
                        fill=theme["muted"], anchor="middle"))
        out.append(text(x1 + 14, y1 + 5, f"{v1}%", size=15, fill=theme["text"], weight=600))
        out.append(text(x1 + 64, y1 + 5, SERIES[s][0].lower(), size=12, fill=theme["muted"]))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    folder = Path(__file__).resolve().parent.parent / "docs" / "assets"
    folder.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        (folder / f"results-{name}.svg").write_text(draw(theme), encoding="utf-8")
        print(folder / f"results-{name}.svg")


if __name__ == "__main__":
    main()
