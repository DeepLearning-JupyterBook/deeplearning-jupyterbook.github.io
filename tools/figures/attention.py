"""Figures for 1.9 Attention."""

from style import *


def self_attention():
    fig, ax = canvas(32, 17, unit=0.43)
    words = ["the", "cat", "sat"]
    weights = [0.1, 0.7, 0.2]
    xs = [6, 15, 24]
    for x, w in zip(xs, words):
        box(ax, x - 2, 0.5, 4, 1.4, f"“{w}”", fc=BLUE_L, ec=BLUE)
        for dx, name, fc, ec in ((-2, "K", VIOLET_L, VIOLET), (0.4, "V", GREEN_L, GREEN)):
            box(ax, x + dx, 3.8, 1.6, 1.3, name, fc=fc, ec=ec, weight="bold")
            arrow(ax, (x, 1.9), (x + dx + 0.8, 3.8))
    # the query belongs to the word that is being updated: here "sat"
    box(ax, 28.2, 3.8, 1.6, 1.3, "Q", fc=ORANGE_L, ec=ORANGE, weight="bold")
    arrow(ax, (26.1, 1.7), (28.4, 3.8), colour=ORANGE)
    text(ax, 29.5, 1.0, "query of “sat”:\n“what am I\nlooking for?”", colour=ORANGE,
         fontsize=10.5)
    # one shared line carries the query to every key
    ax.plot([29, 29, xs[0] - 2.1], [5.1, 6.2, 6.2], color=ORANGE, lw=1.8, zorder=3)

    for x, a in zip(xs, weights):
        box(ax, x - 2.6, 7.4, 3.2, 1.4, f"{a:.1f}", fc=ORANGE_L, ec=ORANGE, weight="bold")
        arrow(ax, (x - 2.1, 6.2), (x - 2.1, 7.4), colour=ORANGE)
        arrow(ax, (x - 1.2, 5.1), (x - 0.4, 7.4), colour=VIOLET)
        arrow(ax, (x + 1.2, 5.1), (x + 1.2, 10.6), colour=GREEN)
        arrow(ax, (x - 1.0, 8.8), (x + 0.5, 10.7), colour=ORANGE)
        box(ax, x + 0.2, 10.7, 2, 1.3, "×", fc=WHITE, ec=MUTED, fontsize=15)
        arrow(ax, (x + 1.2, 12.0), (15 + (x - 15) * 0.12, 13.9))
    box(ax, 10.5, 14, 9, 2, "weighted sum of values\n= new vector for “sat”", fc=GREEN_L,
        ec=GREEN, weight="bold", fontsize=11)
    text(ax, 26.3, 15.2, "attention weights =\nsoftmax of Q·K\n(they add up to 1)",
         colour=ORANGE, fontsize=10.5)
    text(ax, 1.6, 4.45, "K: what\nI offer\nV: what\nI pass on", fontsize=10, colour=MUTED)
    save(fig, "building_blocks/attention/self_attention.png")


self_attention()
