"""Figures that show how the building blocks fit together."""

from style import *

KIND = {"conv": (ORANGE_L, ORANGE), "linear": (ORANGE_L, ORANGE), "embed": (BLUE_L, BLUE),
        "act": (VIOLET_L, VIOLET), "attn": (VIOLET_L, VIOLET), "norm": (GREEN_L, GREEN),
        "other": (GREY_L, MUTED)}


def tower(ax, x, title, bricks, width=8, y0=1.2):
    """Stack bricks from top (first) to bottom (last)."""
    h = 1.35
    top = y0 + len(bricks) * (h + 0.35)
    for i, (label, kind) in enumerate(bricks):
        y = top - (i + 1) * (h + 0.35)
        fc, ec = KIND[kind]
        box(ax, x, y, width, h, label, fc=fc, ec=ec, fontsize=11)
        if i:
            arrow(ax, (x + width / 2, y + h + 0.35), (x + width / 2, y + h))
    text(ax, x + width / 2, top + 0.6, title, fontweight="bold")


def lego():
    fig, ax = canvas(30, 16.3, unit=0.43, max_width=9.6)
    tower(ax, 1.5, "A convolutional network", [
        ("convolution (1.1)", "conv"), ("normalisation (1.5)", "norm"),
        ("activation (1.2)", "act"), ("pooling (1.3)", "other"),
        ("⋮ repeat, with skips (1.7)", "other"), ("global pooling (1.3)", "other"),
        ("dropout (1.6)", "other"), ("linear (1.4)", "linear")], width=11)
    tower(ax, 15.5, "A vision / language transformer", [
        ("embeddings + positions (1.8)", "embed"), ("normalisation (1.5)", "norm"),
        ("attention (1.9)  + skip (1.7)", "attn"), ("normalisation (1.5)", "norm"),
        ("linear (1.4) → activation (1.2)", "linear"), ("linear (1.4)  + skip (1.7)", "linear"),
        ("⋮ repeat", "other"), ("linear (1.4)", "linear")], width=13)
    ax.plot([14, 14], [1, 16], color=GRID, lw=1)
    text(ax, 15, 0.4, "orange: weighted sums (learned)    violet: non-linear mixing    "
         "green: rescaling    blue: input", fontsize=10, colour=MUTED)
    save(fig, "building_blocks/overview/lego_blocks.png")


lego()
