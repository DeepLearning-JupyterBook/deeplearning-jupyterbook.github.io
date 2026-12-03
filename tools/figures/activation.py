"""Figures for 1.2 Activation functions."""

from style import *


def neuron():
    fig, ax = canvas(26, 11, unit=0.45)
    ys = [8.4, 5.5, 2.6]
    for y, name, w in zip(ys, ["$x_1$", "$x_2$", "$x_3$"], ["$w_1$", "$w_2$", "$w_3$"]):
        ax.add_patch(plt.Circle((2.2, y), 1.0, facecolor=BLUE_L, edgecolor=BLUE, lw=1.5))
        text(ax, 2.2, y, name, fontsize=14)
        arrow(ax, (3.3, y), (8.6, 5.5 + (y - 5.5) * 0.18), colour=ORANGE)
        text(ax, 5.2, 5.5 + (y - 5.5) * 0.78 + 0.55, w, colour=ORANGE, fontsize=14)
    box(ax, 8.7, 4.1, 5.2, 2.8, "weighted sum\n" r"$z=\sum_i w_i x_i + b$", fc=ORANGE_L,
        ec=ORANGE)
    arrow(ax, (14, 5.5), (16.4, 5.5))
    box(ax, 16.5, 4.1, 4.6, 2.8, "activation\n" r"$a = \phi(z)$", fc=VIOLET_L, ec=VIOLET,
        weight="bold")
    arrow(ax, (21.2, 5.5), (23.2, 5.5))
    ax.add_patch(plt.Circle((24.3, 5.5), 1.0, facecolor=GREEN_L, edgecolor=GREEN, lw=1.5))
    text(ax, 24.3, 5.5, "$a$", fontsize=14)
    text(ax, 11.3, 2.7, "linear part", colour=MUTED, fontsize=11)
    text(ax, 18.8, 2.7, "non-linear part", colour=MUTED, fontsize=11)
    text(ax, 2.2, 0.6, "inputs", colour=BLUE, fontsize=11)
    text(ax, 24.3, 3.5, "output", colour=GREEN, fontsize=11)
    save(fig, "building_blocks/activation/neuron.png")


neuron()
