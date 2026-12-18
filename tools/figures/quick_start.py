"""Figures for 2. Quick start."""

from style import *


def pipeline():
    # Boxes are drawn wide enough that the text keeps a margin to the border.
    fig, ax = canvas(26.1, 8.6, unit=0.368, max_width=9.6)
    box(ax, 0.5, 4.3, 5.2, 2.6, "1. Data\nimages + labels", fc=BLUE_L, ec=BLUE, fontsize=10.5)
    box(ax, 6.9, 4.3, 4.9, 2.6, "2. Model\nmakes a guess", fc=ORANGE_L, ec=ORANGE, fontsize=10.5)
    box(ax, 13.0, 4.3, 5.4, 2.6, "3. Loss\nhow wrong is it?", fc=VIOLET_L, ec=VIOLET, fontsize=10.5)
    box(ax, 19.6, 4.3, 6.0, 2.6, "4. Backpropagation\nwho is to blame?", fc=VIOLET_L, ec=VIOLET,
        fontsize=10.5)
    box(ax, 7.6, 0.4, 7.4, 2.4, "5. Optimiser\nnudges every weight", fc=GREEN_L, ec=GREEN,
        fontsize=10.5)
    for a, b in ((5.7, 6.9), (11.8, 13.0), (18.4, 19.6)):
        arrow(ax, (a, 5.6), (b, 5.6))
    arrow(ax, (22.6, 4.3), (15.0, 1.6), rad=-0.25)
    arrow(ax, (9.2, 2.8), (9.2, 4.3), colour=GREEN, lw=2.5)
    text(ax, 13.0, 3.6, "repeat for many\nsmall batches", colour=MUTED, fontsize=10)
    text(ax, 13.05, 8.0, "The training loop", fontweight="bold", fontsize=13)
    text(ax, 3.1, 7.4, "image batch →", colour=MUTED, fontsize=9.5)
    save(fig, "quick_start/training_loop.png")


def data_split():
    fig, ax = canvas(30, 8, unit=0.43)
    parts = [(0.5, 20, "Training set\nthe model learns from these", BLUE_L, BLUE),
             (20.8, 4.2, "Validation\nset", ORANGE_L, ORANGE),
             (25.3, 4.2, "Test\nset", GREEN_L, GREEN)]
    for x, w, label, fc, ec in parts:
        box(ax, x, 3.6, w, 2.8, label, fc=fc, ec=ec, fontsize=11)
    text(ax, 10.5, 2.3, "used at every step", colour=BLUE, fontsize=11)
    text(ax, 22.9, 2.0, "used to\nmake choices", colour=ORANGE, fontsize=10)
    text(ax, 27.4, 2.0, "used once,\nat the end", colour=GREEN, fontsize=10)
    text(ax, 15, 7.3, "Three sets of examples that never overlap", fontweight="bold")
    save(fig, "quick_start/data_split.png")


pipeline()
data_split()
