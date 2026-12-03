"""Figures for 1.6 Dropout."""

import numpy as np
from style import *

LAYERS = [4, 6, 6, 2]
XS = [3, 8, 13, 18]


def draw(dropped, title, subtitle, colour):
    fig, ax = canvas(21, 14, unit=0.42)
    pos = [[(x, 6.4 + ((n - 1) / 2 - i) * 1.8) for i in range(n)] for x, n in zip(XS, LAYERS)]
    for li in range(len(LAYERS) - 1):
        for i, a in enumerate(pos[li]):
            for j, b in enumerate(pos[li + 1]):
                if (li, i) not in dropped and (li + 1, j) not in dropped:
                    ax.plot([a[0], b[0]], [a[1], b[1]], color="#b5b5b5", lw=0.8, zorder=1)
    for li, layer in enumerate(pos):
        for i, (x, y) in enumerate(layer):
            off = (li, i) in dropped
            fc, ec = [(BLUE_L, BLUE), (ORANGE_L, ORANGE), (ORANGE_L, ORANGE),
                      (GREEN_L, GREEN)][li]
            ax.add_patch(plt.Circle((x, y), 0.65, facecolor=WHITE if off else fc,
                                    edgecolor=RED if off else ec, lw=1.6, zorder=3,
                                    linestyle="--" if off else "-"))
            if off:
                text(ax, x, y, "×", colour=RED, fontsize=15, fontweight="bold")
    text(ax, 10.5, 13.2, title, fontweight="bold", colour=colour, fontsize=13)
    text(ax, 10.5, 12.3, subtitle, fontsize=11, colour=MUTED)
    for x, name in zip(XS, ["input", "hidden", "hidden", "output"]):
        text(ax, x, 0.5, name, fontsize=11, colour=MUTED)
    return to_frame(fig)


def dropout_gif():
    rng = np.random.default_rng(3)
    frames = [draw(set(), "The full network", "all units present", INK)]
    for step in range(1, 6):
        dropped = {(li, int(i)) for li in (1, 2)
                   for i in rng.choice(LAYERS[li], size=3, replace=False)}
        frames.append(draw(dropped, f"Training, step {step}  (p = 0.5)",
                           "a new random half of the hidden units is switched off", RED))
    frames.append(draw(set(), "Testing: model.eval()", "all units are used, nothing is random",
                       GREEN))
    save_gif(frames, "building_blocks/dropout/dropout.gif", ms=1300)


dropout_gif()
