"""Figures for 1.8 Embeddings."""

from matplotlib import cbook
import numpy as np
from style import *


def token_embedding():
    fig, ax = canvas(30, 12, unit=0.45)
    words = ["the", "cat", "sat"]
    ids = [0, 2, 3]
    table = [[".1", "-.3", ".8", ".0"], [".5", ".2", "-.1", ".7"], [".9", ".4", ".3", "-.6"],
             ["-.2", ".6", ".1", ".2"], [".3", "-.8", ".5", ".4"]]
    vocab = ["the", "dog", "cat", "sat", "ran"]
    fills = [BLUE_L, VIOLET_L, ORANGE_L]
    text(ax, 2.5, 11, "1. Text → IDs", fontweight="bold")
    for k, (w, i) in enumerate(zip(words, ids)):
        y = 7.6 - k * 2
        box(ax, 0.5, y, 2.4, 1.3, w, fc=fills[k], ec=MUTED)
        arrow(ax, (3.1, y + 0.65), (4.1, y + 0.65))
        box(ax, 4.2, y, 1.3, 1.3, str(i), fc=fills[k], ec=MUTED)

    text(ax, 13, 11, "2. Look up one row per ID", fontweight="bold")
    colours = {(i, c): fills[k] for k, i in enumerate(ids) for c in range(4)}
    grid(ax, 11, 2.8, table, size=1.3, colours=colours, fontsize=11)
    for r, w in enumerate(vocab):
        text(ax, 10.6, 2.8 + (4 - r) * 1.3 + 0.65, f"{r}  {w}", ha="right", fontsize=11,
             colour=MUTED)
    text(ax, 13.6, 1.8, "embedding table (learned)\nvocabulary × dimensions = 5 × 4",
         colour=ORANGE, fontsize=11, va="top")
    arrow(ax, (6.2, 6.2), (8.3, 6.2))
    arrow(ax, (17, 6.2), (19.8, 6.2))

    text(ax, 23.7, 11, "3. A sequence of vectors", fontweight="bold")
    grid(ax, 21, 4.2, [table[i] for i in ids], size=1.3, colours={
        (k, c): fills[k] for k in range(3) for c in range(4)}, fontsize=11)
    text(ax, 23.6, 3.3, "tokens × dimensions = 3 × 4", colour=GREEN, fontsize=11)
    save(fig, "building_blocks/embeddings/token_embedding.png")


def patch_embedding():
    # A sample photograph that ships with matplotlib.
    img = plt.imread(cbook.get_sample_data("grace_hopper.jpg"))
    img = img[:512, :512]
    n, p = 4, 128
    fig, ax = canvas(34, 12, unit=0.42)

    def show(patch, x, y, s):
        ax.imshow(patch, extent=(x, x + s, y, y + s), interpolation="antialiased", zorder=2)

    text(ax, 4.2, 11.1, "1. Image", fontweight="bold")
    show(img, 0.7, 2.7, 7)
    arrow(ax, (8.2, 6.2), (9.5, 6.2))
    text(ax, 13.6, 11.1, "2. Cut into patches", fontweight="bold")
    for r in range(n):
        for c in range(n):
            show(img[r * p:(r + 1) * p, c * p:(c + 1) * p], 10 + c * 1.95,
                 2.5 + (n - 1 - r) * 1.95, 1.7)
    arrow(ax, (18.2, 6.2), (19.5, 6.2))
    text(ax, 27, 11.1, "3. Flatten, then one linear layer", fontweight="bold")
    for k in range(4):
        y = 8.2 - k * 1.9
        show(img[:p, k * p:(k + 1) * p], 19.9, y, 1.5)
        arrow(ax, (21.6, y + 0.75), (23, y + 0.75))
        box(ax, 23.1, y + 0.1, 3.3, 1.3, "linear", fc=ORANGE_L, ec=ORANGE, fontsize=11)
        arrow(ax, (26.5, y + 0.75), (27.9, y + 0.75))
        for j in range(5):
            cell(ax, 28.1 + j * 1.0, y + 0.25, 1.0, 1.0, fc=GREEN_L, ec=GREEN)
    text(ax, 25, 1.5, "⋮   (same weights for every patch)", colour=MUTED, fontsize=11)
    text(ax, 13.8, 1.3, "16 patches = 16 tokens", colour=MUTED, fontsize=11)
    ax.set_xlim(0, 34)
    ax.set_ylim(0, 12)
    save(fig, "building_blocks/embeddings/patch_embedding.png")


token_embedding()
patch_embedding()
