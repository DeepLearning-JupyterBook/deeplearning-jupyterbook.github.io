"""Shared look for all figures in the book.

Every figure script imports this module, so colours and fonts stay consistent.
Change a colour here, re-run ``python tools/figures/make_all.py`` and every figure
is updated.
"""

from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

IMGS = Path(__file__).resolve().parents[2] / "imgs"

# Colour = role. The same role has the same colour in every figure of the book.
INK = "#191919"
MUTED = "#666666"
GRID = "#c9c9c9"
BLUE = "#257de0"    # input
ORANGE = "#f47230"  # weights / kernel / anything learnable
GREEN = "#008a17"   # output
VIOLET = "#6a4ce2"  # attention / extra role
RED = "#ec4647"     # dropped / removed

BLUE_L = "#dcebfb"
ORANGE_L = "#fde6d8"
GREEN_L = "#d6efd9"
VIOLET_L = "#e7e2fb"
GREY_L = "#eeeeee"
WHITE = "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "text.color": INK,
    "mathtext.fontset": "dejavusans",
})


MAX_WIDTH_INCHES = 8.0   # a figure is shown about 7-8 inches wide on a page: keep text readable


def canvas(width, height, unit=0.5, max_width=MAX_WIDTH_INCHES):
    """A blank drawing board measured in grid units (origin bottom-left).

    Wide boards are shrunk to MAX_WIDTH_INCHES while the font sizes stay the same,
    so the text is not tiny when the picture is scaled to the width of the page.
    """
    unit = min(unit, max_width / width)
    fig = plt.figure(figsize=(width * unit, height * unit))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def cell(ax, x, y, w=1, h=1, fc=WHITE, ec=GRID, lw=1.0, **kw):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, **kw))


def grid(ax, x, y, values, size=1, fc=WHITE, ec=GRID, fontsize=12, fmt="{}", colours=None):
    """Draw a matrix of numbers. (x, y) is the bottom-left corner.

    ``colours`` maps (row, column) to a fill colour for highlighted cells.
    """
    rows = len(values)
    for r, row in enumerate(values):
        for c, v in enumerate(row):
            colour = (colours or {}).get((r, c), fc)
            cx, cy = x + c * size, y + (rows - 1 - r) * size
            cell(ax, cx, cy, size, size, fc=colour, ec=ec)
            if v is not None and v != "":
                ax.text(cx + size / 2, cy + size / 2, fmt.format(v), ha="center",
                        va="center", fontsize=fontsize)


def outline(ax, x, y, w, h, colour=ORANGE, lw=3, ls="-"):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=colour, linewidth=lw,
                           linestyle=ls, zorder=5))


def box(ax, x, y, w, h, label, fc=BLUE_L, ec=BLUE, fontsize=12, weight="normal"):
    """A rounded box with a centred label."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.25",
                                facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=2))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fontsize,
            fontweight=weight, zorder=3)


def arrow(ax, start, end, colour=MUTED, lw=1.8, rad=0.0, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                                 color=colour, linewidth=lw, zorder=4,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0, **kw))


def text(ax, x, y, s, fontsize=12, colour=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=fontsize, color=colour, ha=ha, va=va, zorder=6, **kw)


def save(fig, relpath, dpi=150):
    path = IMGS / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=WHITE)
    plt.close(fig)
    print("wrote", path.relative_to(IMGS.parent))


def to_frame(fig, dpi=100):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=WHITE)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(frames, relpath, ms=900, last_ms=2500):
    path = IMGS / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    durations = [ms] * (len(frames) - 1) + [last_ms]
    frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT,
                         dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=True)
    print("wrote", path.relative_to(IMGS.parent))
