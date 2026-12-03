"""Figures for 2. Quick start."""

from style import *


def pipeline():
    fig, ax = canvas(32.5, 12, unit=0.43)
    box(ax, 0.5, 6, 5.4, 2.6, "1. Data\nimages + labels", fc=BLUE_L, ec=BLUE)
    box(ax, 8.5, 6, 5.4, 2.6, "2. Model\nmakes a guess", fc=ORANGE_L, ec=ORANGE)
    box(ax, 16.5, 6, 5.4, 2.6, "3. Loss\nhow wrong is it?", fc=VIOLET_L, ec=VIOLET)
    box(ax, 24.3, 6, 7.6, 2.6, "4. Backpropagation\nwho is to blame?", fc=VIOLET_L, ec=VIOLET)
    box(ax, 12, 0.9, 9, 2.4, "5. Optimiser\nnudges every weight", fc=GREEN_L, ec=GREEN)
    for a, b in ((5.9, 8.5), (13.9, 16.5), (21.9, 24.3)):
        arrow(ax, (a, 7.3), (b, 7.3))
    arrow(ax, (28.1, 6), (21.1, 2.1), rad=-0.25)
    arrow(ax, (12, 2.1), (11.2, 6), colour=GREEN, rad=-0.35, lw=2.5)
    text(ax, 15.5, 4.6, "repeat for many\nsmall batches", colour=MUTED, fontsize=11)
    text(ax, 15.5, 11, "The training loop", fontweight="bold", fontsize=14)
    text(ax, 3.2, 9.6, "image batch →", colour=MUTED, fontsize=10)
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
