"""Figures for 1.5 Normalisation."""

import numpy as np
from style import *


def before_after():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 2)) * [2.6, 0.8] + [6.0, 3.5]
    z = (x - x.mean(0)) / x.std(0)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharex=True, sharey=True)
    for ax, data, colour, title in ((axes[0], x, BLUE, "Before"),
                                    (axes[1], z, GREEN, "After normalisation")):
        ax.scatter(*data.T, s=18, color=colour, alpha=0.65, edgecolor="none")
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        ax.axvline(0, color=GRID, lw=1, zorder=0)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("feature 1")
        ax.set_xlim(-4, 14)
        ax.set_ylim(-4, 7)
        ax.set_aspect("equal")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("feature 2")
    fig.tight_layout()
    save(fig, "building_blocks/normalisation/before_after.png")


def axes_figure():
    """Which numbers share one mean and one standard deviation?

    Rows are samples of a batch, columns are channels, and the small squares inside
    one box are the spatial positions of that channel.
    """
    fig, ax = canvas(40, 15.5, unit=0.36)
    batch, chans = 4, 6
    panels = [
        ("Batch norm", "one channel,\nacross the batch", lambda b, c: c == 1),
        ("Layer norm", "one sample,\nacross all channels*", lambda b, c: b == 1),
        ("Instance norm", "one sample,\none channel", lambda b, c: b == 1 and c == 1),
        ("Group norm", "one sample,\none group of channels", lambda b, c: b == 1 and c < 3),
    ]
    for i, (title, sub, selected) in enumerate(panels):
        x0 = 2.4 + i * 9.6
        text(ax, x0 + 3.6, 14.7, title, fontweight="bold")
        text(ax, x0 + 3.6, 4.2, sub, fontsize=10.5)
        for b in range(batch):
            for c in range(chans):
                on = selected(b, c)
                cx, cy = x0 + c * 1.2, 6.4 + (batch - 1 - b) * 1.5
                cell(ax, cx, cy, 1.05, 1.35, fc=ORANGE if on else BLUE_L, ec=WHITE)
        text(ax, x0 + 3.6, 13.3, "channels →", colour=MUTED, fontsize=10)
        text(ax, x0 - 0.65, 9.4, "← samples in the batch", colour=MUTED, fontsize=10,
             rotation=90)
    text(ax, 20, 1.3, "Orange = the values that are averaged together to get one mean and one "
         "standard deviation.\n*In transformers, layer norm is applied to each token separately, "
         "across its features.", fontsize=10, colour=MUTED)
    save(fig, "building_blocks/normalisation/which_axis.png")


before_after()
axes_figure()
