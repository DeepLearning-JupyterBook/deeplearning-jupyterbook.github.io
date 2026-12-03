"""Figures for 1.1 Convolution."""

import numpy as np
from style import *

IMG = np.array([[1, 2, 0, 1, 3],
                [0, 1, 3, 2, 1],
                [2, 0, 1, 0, 2],
                [1, 3, 2, 1, 0],
                [0, 1, 0, 2, 1]])
KERNEL = np.array([[1, 0, -1],
                   [1, 0, -1],
                   [1, 0, -1]])


def sliding_gif():
    out = np.array([[int((IMG[r:r + 3, c:c + 3] * KERNEL).sum()) for c in range(3)]
                    for r in range(3)])
    frames = []
    for step in range(9):
        r, c = divmod(step, 3)
        fig, ax = canvas(17, 9)
        text(ax, 2.9, 7.6, "Input (5×5)", colour=BLUE, fontweight="bold")
        grid(ax, 0.4, 2, IMG.tolist(), fc=BLUE_L,
             colours={(r + i, c + j): ORANGE_L for i in range(3) for j in range(3)})
        outline(ax, 0.4 + c, 2 + (2 - r), 3, 3)

        text(ax, 8.2, 7.6, "Kernel (3×3)", colour=ORANGE, fontweight="bold")
        grid(ax, 6.7, 3, KERNEL.tolist(), fc=ORANGE_L)

        text(ax, 14.5, 7.6, "Output (3×3)", colour=GREEN, fontweight="bold")
        shown = [[int(out[i, j]) if i * 3 + j <= step else "" for j in range(3)]
                 for i in range(3)]
        grid(ax, 13, 3, shown, fc=WHITE, colours={(r, c): GREEN_L})
        outline(ax, 13 + c, 3 + (2 - r), 1, 1, colour=GREEN)
        arrow(ax, (10.1, 4.5), (12.6, 4.5))

        patch = IMG[r:r + 3, c:c + 3]
        terms = " + ".join(f"({patch[i].tolist()[j]}×{KERNEL[i, j]})"
                           for i in range(3) for j in (0, 2))
        text(ax, 8.5, 0.9, f"{terms} = {out[r, c]}", fontsize=11)
        text(ax, 8.5, 0.25, "(the middle column is multiplied by 0, so it is not written)",
             fontsize=9, colour=MUTED)
        frames.append(to_frame(fig))
    save_gif(frames, "building_blocks/convolution/sliding_window.gif", ms=1400)


def padding_stride():
    """Where the kernel is allowed to stand, for three settings."""
    fig, ax = canvas(26, 10.5, unit=0.45)

    def panel(x0, title, sub, pad, stride):
        n, k = 5, 3
        total = n + 2 * pad
        left = x0 + (7 - total) / 2
        bottom = 1.9 + (7 - total) / 2
        for r in range(total):
            for c in range(total):
                inside = pad <= r < pad + n and pad <= c < pad + n
                cell(ax, left + c, bottom + r, fc=BLUE_L if inside else WHITE,
                     ls="-" if inside else "--", ec=GRID)
                if not inside:
                    text(ax, left + c + 0.5, bottom + r + 0.5, "0", colour=MUTED, fontsize=9)
        positions = range(0, total - k + 1, stride)
        for r in positions:
            for c in positions:
                # a dot marks every place where the kernel centre stops
                ax.plot(left + c + k / 2, bottom + total - r - k / 2, "o", color=ORANGE, ms=7)
        outline(ax, left, bottom + total - k, k, k)
        m = len(positions)
        text(ax, x0 + 3.5, 9.8, title, fontweight="bold")
        text(ax, x0 + 3.5, 1.1, sub, colour=MUTED, fontsize=11)
        text(ax, x0 + 3.5, 0.35, f"output: {m}×{m}", colour=GREEN, fontweight="bold")

    panel(0.5, "No padding, stride 1", "input 5×5, kernel 3×3", 0, 1)
    panel(9.5, "Padding 1, stride 1", "output keeps the input size", 1, 1)
    panel(18.5, "Padding 1, stride 2", "kernel jumps 2 pixels", 1, 2)
    save(fig, "building_blocks/convolution/padding_stride.png")


def dilation():
    fig, ax = canvas(28, 11, unit=0.45)
    for i, d in enumerate((1, 2, 3)):
        x0 = 0.8 + i * 9.4
        span = d * 2 + 1
        offset = (7 - span) // 2
        for r in range(7):
            for c in range(7):
                inside = offset <= r < offset + span and offset <= c < offset + span
                used = inside and (r - offset) % d == 0 and (c - offset) % d == 0
                cell(ax, x0 + c, 2 + r, fc=ORANGE if used else (ORANGE_L if inside else BLUE_L),
                     ec=WHITE if used else GRID, lw=2.5 if used else 1.0)
        outline(ax, x0 + offset, 2 + offset, span, span, colour=INK, lw=2)
        text(ax, x0 + 3.5, 10.1, f"dilation = {d}", fontweight="bold")
        text(ax, x0 + 3.5, 1.15, f"covers {span}×{span} pixels", colour=INK, fontsize=11)
        text(ax, x0 + 3.5, 0.4, "uses 9 weights", colour=MUTED, fontsize=11)
    save(fig, "building_blocks/convolution/dilation.png")


def channels():
    """3 input channels, K kernels, K output channels."""
    fig, ax = canvas(28, 15, unit=0.45)

    def stack(x, y, n, size, fc, ec, step=0.55):
        for i in range(n - 1, -1, -1):
            cell(ax, x + i * step, y + i * step, size, size, fc=fc[i % len(fc)], ec=ec, lw=1.5,
                 zorder=2 + (n - i))

    stack(1, 4.5, 3, 5, ["#f9d0d0", "#d6efd9", "#dcebfb"], MUTED)
    text(ax, 4, 12.2, "Input\n3 channels (R, G, B)", colour=BLUE, fontweight="bold")
    text(ax, 3.5, 3.4, "shape: (3, H, W)", colour=MUTED, fontsize=11)

    ys = [9.6, 5.9, 1.2]
    names = ["kernel 1", "kernel 2", "kernel K"]
    for y, name in zip(ys, names):
        stack(11.2, y, 3, 2, [ORANGE_L], ORANGE, step=0.4)
        text(ax, 15.8, y + 1.4, name, colour=INK, fontsize=11)
        arrow(ax, (8.3, 7.4), (10.8, y + 1.4))
        arrow(ax, (17.4, y + 1.4), (19.8, y + 1.4))
    text(ax, 12.4, 4.4, "⋮", fontsize=20, colour=MUTED)
    text(ax, 13.3, 14, "K kernels, each (3, k, k)", colour=ORANGE, fontweight="bold")

    for y in ys:
        cell(ax, 20.2, y, 2.8, 2.8, fc=GREEN_L, ec=GREEN, lw=1.5)
    text(ax, 21.6, 4.4, "⋮", fontsize=20, colour=MUTED)
    text(ax, 25.6, 7.4, "Output\nK feature\nmaps", colour=GREEN, fontweight="bold")
    text(ax, 21.6, 0.5, "shape: (K, H', W')", colour=MUTED, fontsize=11)
    save(fig, "building_blocks/convolution/channels.png")


def receptive_field():
    fig, ax = canvas(28, 11, unit=0.45)

    def layer(x0, n, highlight, centre, title):
        offset = (7 - n) / 2
        for r in range(n):
            for c in range(n):
                dist = max(abs(r - n // 2), abs(c - n // 2))
                fc = highlight if dist <= centre else WHITE
                cell(ax, x0 + offset + c, 2 + offset + r, fc=fc)
        text(ax, x0 + 3.5, 10.1, title, fontweight="bold")

    layer(0.8, 7, BLUE_L, 2, "Input")
    layer(10.5, 7, ORANGE_L, 1, "After 1st 3×3 layer")
    layer(20.2, 7, GREEN_L, 0, "After 2nd 3×3 layer")
    arrow(ax, (18.3, 5.5), (19.9, 5.5))
    arrow(ax, (8.6, 5.5), (10.2, 5.5))
    text(ax, 23.7, 1.0, "one output unit…", colour=GREEN, fontsize=11)
    text(ax, 14.0, 1.0, "each looks at 3×3 units…", fontsize=11)
    text(ax, 4.3, 1.0, "5×5 input pixels", colour=BLUE, fontsize=11)
    save(fig, "building_blocks/convolution/receptive_field.png")


sliding_gif()
padding_stride()
dilation()
channels()
receptive_field()
