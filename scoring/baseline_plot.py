"""Draw the timing comparison with standard SVG primitives. No plot library needed."""
from html import escape


def render(rows, stats):
    """Return a self-contained chart with a common zero for all BAS differences."""
    rows = sorted(rows, key=lambda x: x["b_minus_fixed_bas"], reverse=True)
    n = len(rows)
    h = 233 + 34 * n
    ink, grey, teal, rust = "#132e41", "#526777", "#047565", "#b44725"
    number = stats["b_better_routines"]["bas"]
    title = f"Music-only B scores higher on BAS than {number} of {n} fixed routines"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="990" height="{h}" '
           f'viewBox="0 0 990 {h}" role="img" aria-labelledby="title desc">',
           f'<title id="title">{title}</title>',
           '<desc id="desc">Mean Beat Alignment Score on the same 15 tracks. '
           'Positive differences favor B. Negative differences favor fixed playback.</desc>',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<g font-family="Arial, Helvetica, sans-serif">']

    def text(x, y, value, size=15, weight=400, color=ink, align="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{align}">{escape(value)}</text>')

    def rect(x, y, w, height, color, radius=0):
        out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{height}" '
                   f'rx="{radius}" fill="{color}"/>')

    def pos(delta):
        return 535 + 2840 * delta

    text(26, 31, "DANCE AGENT    /    BASELINE SENSITIVITY", 13, 700, teal)
    text(26, 69, title, 26, 700)
    text(26, 99, f"Each routine replays on all 15 tracks. B averages {stats['music_only']['bas']:.4f} "
         "across those tracks, using two seeds per track.", 17, 400, grey)
    rect(26, 117, 938, 1, "#cedce1")
    for x, heading, anchor in [(26, "ID", "start"), (111, "Fixed routine", "start"),
                               (369, "BAS", "end"), (964, "B − fixed", "end")]:
        text(x, 147, heading, 14, 700, grey, anchor)
    text(pos(0) - 12, 147, "Fixed higher", 14, 700, rust, "end")
    text(pos(0) + 12, 147, "B higher", 14, 700, teal)
    for i, row in enumerate(rows):
        if row["routine"] in ("House", "HipHop"):
            rect(17, 160 + 34 * i, 956, 34, "#e7f2fa", 4)
        elif i % 2 == 0:
            rect(17, 160 + 34 * i, 956, 34, "#f6f9fa", 4)
    for tick in (-0.04, 0, 0.04, 0.08):
        rect(pos(tick) - 0.5, 160, 1, n * 34, "#607985" if not tick else "#d6e1e6")
        text(pos(tick), h - 52, f"{tick:+.2f}" if tick else "0", 13, 400, grey, "middle")
    for i, row in enumerate(rows):
        rid = row["routine"]
        label = {"House": "House (main A)", "HipHop": "LA-style Hip-Hop (earlier A)"}.get(rid, row["genre"])
        weight = 700 if rid in ("House", "HipHop") else 400
        y = 177 + 34 * i
        text(26, y + 5, rid, 14, 700, grey)
        text(111, y + 5, label, 15, weight)
        text(369, y + 5, f"{row['bas']:.4f}", 15, weight, ink, "end")
        diff = row["b_minus_fixed_bas"]
        color = teal if diff > 0 else rust
        rect(pos(min(diff, 0)), y - 6, abs(pos(diff) - pos(0)), 12, color, 2)
        text(964, y + 5, f"{diff:+.4f}", 15, 700, color, "end")
    text(26, h - 19, "The highlighted rows show the main House baseline and the earlier Hip-Hop baseline. "
         "Differences use unrounded means.", 14, 400, grey)
    return "\n".join([*out, "</g>", "</svg>", ""])
