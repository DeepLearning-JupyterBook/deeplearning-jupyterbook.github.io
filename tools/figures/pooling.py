"""Figures for 1.3 Pooling."""

from style import *

IMG = [[1, 3, 2, 0],
       [5, 7, 1, 4],
       [0, 2, 9, 6],
       [4, 2, 3, 2]]


def block(r, c):
    return [IMG[r + i][c + j] for i in range(2) for j in range(2)]


def pooling_gif():
    frames = []
    steps = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for s, (r, c) in enumerate(steps):
        fig, ax = canvas(18, 11)
        text(ax, 3, 8.2, "Input (4×4)", colour=BLUE, fontweight="bold")
        grid(ax, 1, 3.3, IMG, fc=BLUE_L,
             colours={(2 * r + i, 2 * c + j): ORANGE_L for i in range(2) for j in range(2)})
        outline(ax, 1 + 2 * c, 3.3 + 2 * (1 - r), 2, 2)
        for y, name, fun in ((6.4, "Max pooling", max),
                             (1.5, "Average pooling", lambda v: sum(v) / 4)):
            values = [["", ""], ["", ""]]
            for rr, cc in steps[:s + 1]:
                values[rr][cc] = f"{fun(block(2 * rr, 2 * cc)):g}"
            grid(ax, 12.5, y, values, size=1.5, colours={(r, c): GREEN_L}, fontsize=14)
            outline(ax, 12.5 + 1.5 * c, y + 1.5 * (1 - r), 1.5, 1.5, colour=GREEN)
            text(ax, 14, y + 3.6, name, colour=GREEN, fontweight="bold")
        arrow(ax, (5.6, 6), (12, 7.9))
        arrow(ax, (5.6, 4.6), (12, 3))
        v = block(2 * r, 2 * c)
        text(ax, 8.6, 9.4, f"max({', '.join(map(str, v))}) = {max(v)}", fontsize=11)
        text(ax, 8.6, 1.6, f"({' + '.join(map(str, v))}) / 4 = {sum(v) / 4:g}", fontsize=11)
        text(ax, 3, 2.3, "window 2×2, stride 2", colour=MUTED, fontsize=11)
        frames.append(to_frame(fig))
    save_gif(frames, "building_blocks/pooling/max_average.gif", ms=1600)


def global_pooling():
    fig, ax = canvas(24, 9, unit=0.45)
    for i, (x, y) in enumerate([(3.0, 3.4), (2.2, 2.6), (1.4, 1.8)]):
        cell(ax, x, y, 4.5, 4.5, fc=BLUE_L, ec=BLUE, lw=1.5)
    text(ax, 4.5, 0.8, "C feature maps\n(C, H, W)", fontsize=11)
    arrow(ax, (8.4, 5), (13.6, 5))
    text(ax, 11, 6.4, "average (or max)\nover each whole map", fontsize=11)
    for i in range(3):
        cell(ax, 14.5, 5.9 - i * 1.5, 1.4, 1.4, fc=GREEN_L, ec=GREEN, lw=1.5)
    text(ax, 15.2, 0.8, "C numbers\n(C, 1, 1)", fontsize=11)
    text(ax, 20.2, 5, "Same output size\nfor any H and W", colour=GREEN, fontweight="bold",
         fontsize=11)
    save(fig, "building_blocks/pooling/global_pooling.png")


pooling_gif()
global_pooling()
