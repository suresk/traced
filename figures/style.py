"""What the figure scripts share: the page's fonts and colors, where figures go, and the
table-of-numbers figure. Figures are written to figures/out/ (PNG at 300 dpi, or an HTML
fragment the book's build sets inline). Run a figure script from the code/ directory:

    python figures/ch01.py
"""
import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# In the book's own tree the figures go to the book; in a clone of this repository alone they
# go to figures/out/.
_BOOK = Path(__file__).resolve().parent.parent.parent / "book" / "figures"
OUT = _BOOK if _BOOK.is_dir() else Path(__file__).resolve().parent / "out"
WIDTH = 6.1  # inches: the text measure of the 7.5 in page
INK, MUTED, RULE = "#1d2329", "#5d6973", "#d5dadf"
ACCENT, TEAL, VIOLET, GOLD = "#c2410c", "#0f6d75", "#6d3fa8", "#8a6d1b"

for f in ("/System/Library/Fonts/Avenir Next.ttc",):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": ["Avenir Next", "Helvetica Neue", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "figure.dpi": 100, "image.interpolation": "nearest", "image.cmap": "gray",
})


def save(fig, name):
    """Write a figure at its own size (keep it at most WIDTH inches wide)."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


def bare(ax):
    """An image panel: no ticks, no frame."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def gray(v, lo=0.0, hi=1.0):
    """Background and text colors for a value shown as a gray level (lo black, hi white)."""
    t = min(1.0, max(0.0, (v - lo) / (hi - lo)))
    g = round(17 + t * (255 - 17))
    return f"#{g:02x}{g:02x}{g:02x}", ("#6f7a83" if t == 0 else "#f2f2f2" if t < 0.55 else "#111111")


def diverging(v, scale):
    """Blue for negative, red for positive, white at zero (matplotlib's RdBu_r)."""
    r, g, b, _ = plt.get_cmap("RdBu_r")(0.5 + 0.5 * max(-1.0, min(1.0, v / scale)))
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}", ("#f2f2f2" if abs(v / scale) > 0.6 else "#111111")


def grid(values, fmt="{}", color=gray, mark=(), mark2=(), headers=True, cls="", rows=None, cols=None, label=None):
    """A 2-D tensor (or nested list) as an HTML table, each cell colored by its value.

    color(v) returns (background, text). mark and mark2 are sets of (row, column) to outline.
    rows and cols give the header numbers (default 0, 1, 2, ...).
    """
    values = [[v.item() if hasattr(v, "item") else v for v in row] for row in values]  # Python ints or floats
    rows = rows if rows is not None else range(len(values))
    cols = cols if cols is not None else range(len(values[0]))
    out = [f'<table class="grid {cls}">']
    if headers:
        out.append("<tr><th></th>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>")
    for r, row in zip(rows, values):
        cells = []
        for c, v in zip(cols, row):
            bg, fg = color(v)
            k = " class=\"hl\"" if (r, c) in mark else " class=\"hl2\"" if (r, c) in mark2 else ""
            cells.append(f'<td{k} style="background:{bg};color:{fg}">{html.escape(fmt.format(v))}</td>')
        out.append("<tr>" + (f"<th>{r}</th>" if headers else "") + "".join(cells) + "</tr>")
    out.append("</table>")
    table = "\n".join(out)
    return f'<div><p class="grid-label">{html.escape(label)}</p>{table}</div>' if label else table


def row(*parts):
    """Grids side by side; a string that is not a table (such as "×" or "=") is set as an operator."""
    return '<div class="grid-row">' + "".join(p if p.lstrip().startswith("<") else f'<span class="grid-op">{html.escape(p)}</span>' for p in parts) + "</div>"


def save_html(text, name):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text + "\n")


CHIP_COLORS = ["#fde3d3", "#d6ecf0", "#e6dcf4", "#def0d3", "#fbe9b7", "#f6d6df", "#dfe4f6", "#e9e4dc"]


def chips(tokens, ids=None, colors=None):
    """A row of tokens as colored boxes, each over its id. A leading space is shown as a dot."""
    out = []
    for n, tok in enumerate(tokens):
        color = colors[n] if colors else CHIP_COLORS[n % len(CHIP_COLORS)]
        shown = html.escape(tok).replace(" ", '<span class="sp">·</span>')
        under = f'<span class="chip-id">{ids[n]}</span>' if ids is not None else ""
        out.append(f'<span class="chip"><span class="chip-t" style="background:{color}">{shown}</span>{under}</span>')
    return '<div class="chips">' + "".join(out) + "</div>"
