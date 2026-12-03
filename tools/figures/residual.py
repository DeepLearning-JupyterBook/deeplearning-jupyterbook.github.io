"""Figures for 1.7 Residual connections."""

from style import *


def residual_block():
    fig, ax = canvas(30, 15, unit=0.43)
    for x0, title, skip in ((1.5, "Plain stack", False), (17, "Residual block", True)):
        text(ax, x0 + 4.5, 14.2, title, fontweight="bold")
        text(ax, x0 + 4.5, 12.9, "input  x", colour=BLUE)
        arrow(ax, (x0 + 4.5, 12.4), (x0 + 4.5, 10.8))
        box(ax, x0 + 1.5, 9.0, 6, 1.7, "layer", fc=ORANGE_L, ec=ORANGE)
        arrow(ax, (x0 + 4.5, 9.0), (x0 + 4.5, 8.0))
        box(ax, x0 + 1.5, 6.2, 6, 1.7, "activation", fc=VIOLET_L, ec=VIOLET)
        arrow(ax, (x0 + 4.5, 6.2), (x0 + 4.5, 5.2))
        box(ax, x0 + 1.5, 3.4, 6, 1.7, "layer", fc=ORANGE_L, ec=ORANGE)
        if skip:
            arrow(ax, (x0 + 4.5, 3.4), (x0 + 4.5, 2.7))
            ax.add_patch(plt.Circle((x0 + 4.5, 2.1), 0.6, facecolor=GREEN_L, edgecolor=GREEN,
                                    lw=1.8, zorder=3))
            text(ax, x0 + 4.5, 2.1, "+", fontsize=16, fontweight="bold")
            ax.plot([x0 + 4.5, x0 + 9.6, x0 + 9.6], [11.5, 11.5, 2.1], color=GREEN, lw=3)
            arrow(ax, (x0 + 9.6, 2.1), (x0 + 5.15, 2.1), colour=GREEN, lw=3)
            text(ax, x0 + 10.5, 6.9, "skip connection", colour=GREEN, rotation=90,
                 fontweight="bold")
            arrow(ax, (x0 + 4.5, 1.5), (x0 + 4.5, 0.9))
            text(ax, x0 + 4.5, 0.4, "output  F(x) + x", colour=GREEN)
            text(ax, x0 + 0.4, 6.9, "F(x)", colour=ORANGE, fontsize=14)
        else:
            arrow(ax, (x0 + 4.5, 3.4), (x0 + 4.5, 0.9))
            text(ax, x0 + 4.5, 0.4, "output  F(x)", colour=GREEN)
    ax.plot([14, 14], [0.5, 14.5], color=GRID, lw=1)
    save(fig, "building_blocks/residual/residual_block.png")


residual_block()
