"""Figures for 1.4 Linear layer."""

from style import *


def linear_layer():
    fig, ax = canvas(28, 13, unit=0.45)
    text(ax, 5.5, 12.2, "As a network", fontweight="bold")
    ins = [9.6, 7.2, 4.8, 2.4]
    outs = [8.4, 6.0, 3.6]
    for i, yi in enumerate(ins):
        for j, yo in enumerate(outs):
            ax.plot([2.3, 8.7], [yi, yo], color=ORANGE if j == 0 else GRID,
                    lw=2 if j == 0 else 1, zorder=3 if j == 0 else 1)
    for ys, x, fc, ec, name in ((ins, 2.3, BLUE_L, BLUE, "x"), (outs, 8.7, GREEN_L, GREEN, "y")):
        for k, y in enumerate(ys):
            ax.add_patch(plt.Circle((x, y), 0.75, facecolor=fc, edgecolor=ec, lw=1.5, zorder=4))
            text(ax, x, y, f"${name}_{k + 1}$")
    text(ax, 5.5, 0.8, "every input connects\nto every output", colour=MUTED, fontsize=11)

    ax.plot([12, 12], [0.5, 12.5], color=GRID, lw=1)
    text(ax, 20, 12.2, "As a matrix multiplication:  " r"$y = Wx + b$", fontweight="bold")
    grid(ax, 13.2, 5.2, [["$y_1$"], ["$y_2$"], ["$y_3$"]], size=1.4, fc=GREEN_L)
    text(ax, 15.5, 7.3, "=", fontsize=18)
    W = [[f"$w_{{{i}{j}}}$" for j in range(1, 5)] for i in range(1, 4)]
    grid(ax, 16.4, 5.2, W, size=1.4, fc=WHITE, colours={(0, j): ORANGE_L for j in range(4)})
    grid(ax, 22.6, 4.5, [[f"$x_{i}$"] for i in range(1, 5)], size=1.4, fc=BLUE_L)
    text(ax, 24.9, 7.3, "+", fontsize=18)
    grid(ax, 25.8, 5.2, [["$b_1$"], ["$b_2$"], ["$b_3$"]], size=1.4, fc=ORANGE_L)
    for x, s in ((13.9, "3×1"), (19.2, "3×4"), (23.3, "4×1"), (26.5, "3×1")):
        text(ax, x, 3.3, s, colour=MUTED, fontsize=11)
    text(ax, 20.5, 1.5, "learnable parameters: 3×4 weights + 3 biases = 15", fontsize=11)
    save(fig, "building_blocks/linear/linear_layer.png")


linear_layer()
