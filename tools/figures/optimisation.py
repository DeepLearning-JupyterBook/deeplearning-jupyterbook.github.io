"""Figures for 3. Optimisation and Learning."""

import numpy as np
from style import *

OUT = "optimisation"


def backprop_graph():
    """A tiny network with real numbers: forward values above, gradients below."""
    fig, ax = canvas(32, 15, unit=0.5)
    # (x position, label, forward value)
    ys = 8.2
    boxes = [(2.4, "input", "x = 2", BLUE_L, BLUE),
             (8.6, "× w₁", "h = 1", ORANGE_L, ORANGE),
             (14.8, "ReLU", "a = 1", VIOLET_L, VIOLET),
             (21.0, "× w₂", "ŷ = 1.5", ORANGE_L, ORANGE),
             (27.2, "loss", "L = 2.25", GREEN_L, GREEN)]
    for x, name, value, fc, ec in boxes:
        box(ax, x - 2.3, ys - 1.0, 4.6, 2.0, name, fc=fc, ec=ec, weight="bold")
        text(ax, x, ys + 1.9, value, colour=ec, fontweight="bold")
    for (x0, *_), (x1, *_) in zip(boxes[:-1], boxes[1:]):
        arrow(ax, (x0 + 2.35, ys), (x1 - 2.35, ys), colour=MUTED)
    # the learnable values are written under the boxes they belong to
    for x, w in ((8.6, "w₁ = 0.5"), (21.0, "w₂ = 1.5")):
        text(ax, x, ys - 1.9, w, colour=ORANGE, fontweight="bold")
    text(ax, 27.2, ys - 1.9, "target y = 3", colour=GREEN, fontweight="bold")
    text(ax, 0.6, ys + 4.2, "forward pass: from the input to the loss", ha="left",
         fontweight="bold", fontsize=13)
    # backward: gradients below
    gy = 3.6
    grads = [(8.6, "∂L/∂w₁ = −9", ORANGE), (14.8, "∂L/∂h = −4.5", RED),
             (21.0, "∂L/∂w₂ = −3", ORANGE), (27.2, "∂L/∂ŷ = −3", RED)]
    xs_back = [27.2, 21.0, 14.8, 8.6]
    for (x, label, colour) in grads:
        text(ax, x, gy, label, colour=colour, fontweight="bold", fontsize=11)
    for a, b in zip(xs_back[:-1], xs_back[1:]):
        arrow(ax, (a - 2.4, gy - 1.1), (b + 2.4, gy - 1.1), colour=RED, lw=2.2)
    text(ax, 1.0, 0.6, "backward pass: the chain rule, one step at a time", ha="left",
         fontweight="bold", fontsize=13, colour=RED)
    save(fig, f"{OUT}/backprop_graph.png")


def learning_rate():
    """Gradient descent on the loss L(w) = w², with five learning rates."""
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4), sharey=True)
    w_grid = np.linspace(-6, 6, 200)
    settings = ((0.05, "too small: slow", BLUE, 12),
                (0.2, "steady", BLUE, 9),
                (0.4, "about right", GREEN, 8),
                (0.75, "overshoots, then settles", "#d98200", 9),
                (1.05, "too large: bounces away", RED, 4))
    for ax, (lr, title, colour, steps) in zip(axes, settings):
        ax.plot(w_grid, w_grid ** 2, color=INK, lw=1.6)
        w = -4.0
        path = [w]
        for _ in range(steps):
            w = w - lr * 2 * w
            path.append(w)
        path = np.array(path)
        keep = np.abs(path) < 6
        ax.plot(path[keep], path[keep] ** 2, "-o", color=colour, lw=1.4, ms=5)
        ax.set_title(f"lr = {lr}\n{title}", fontsize=11, color=colour, fontweight="bold")
        ax.set_xlabel("weight w")
        ax.set_ylim(-1, 36)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("loss")
    fig.tight_layout()
    save(fig, f"{OUT}/learning_rate.png")


def loss_surface():
    """Three two-weight loss landscapes with the downhill direction drawn as arrows."""
    lim = 3.0
    axis = np.linspace(-lim, lim, 240)
    w1, w2 = np.meshgrid(axis, axis)

    def bowl(a, b):
        return 0.5 * a ** 2 + 0.5 * b ** 2

    def bowl_grad(a, b):
        return a, b

    def valley(a, b):                       # minimum off-centre, in a tilted, elongated valley
        u, v = a - 0.9, b + 0.7
        p, q = (u + v) / np.sqrt(2), (u - v) / np.sqrt(2)
        return 0.15 * p ** 2 + 1.2 * q ** 2

    def valley_grad(a, b):
        u, v = a - 0.9, b + 0.7
        p, q = (u + v) / np.sqrt(2), (u - v) / np.sqrt(2)
        return (0.3 * p + 2.4 * q) / np.sqrt(2), (0.3 * p - 2.4 * q) / np.sqrt(2)

    wells = [(-1.5, 0.2, 1.0), (1.5, -0.6, 1.8), (0.0, 1.8, 0.6)]   # (centre w1, centre w2, depth)

    def hills(a, b):                        # three wells of different depth: two local minima, one global
        z = 0.04 * (a ** 2 + b ** 2)
        for ca, cb, depth in wells:
            z = z - depth * np.exp(-((a - ca) ** 2 + (b - cb) ** 2) / 0.9)
        return z

    def hills_grad(a, b):
        ga, gb = 0.08 * a, 0.08 * b
        for ca, cb, depth in wells:
            e = depth * np.exp(-((a - ca) ** 2 + (b - cb) ** 2) / 0.9)
            ga = ga + e * 2 * (a - ca) / 0.9
            gb = gb + e * 2 * (b - cb) / 0.9
        return ga, gb

    def saddle(a, b):                       # up in one direction, down in the other
        return 0.5 * (a ** 2 - b ** 2)

    def saddle_grad(a, b):
        return a, -b

    panels = [("one minimum, in the centre", bowl, bowl_grad),
              ("one minimum, elsewhere", valley, valley_grad),
              ("several minima", hills, hills_grad),
              ("a saddle point", saddle, saddle_grad)]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 7.0))
    axes = list(axes.flat)
    for ax, (title, f, g) in zip(axes, panels):
        z = f(w1, w2)
        levels = 14 if f is not valley else np.append(np.quantile(z, np.linspace(0, 0.6, 14) ** 1.5), z.max())
        ax.contourf(w1, w2, z, levels=levels, cmap="Blues_r", alpha=0.85)
        ax.contour(w1, w2, z, levels=levels, colors="white", linewidths=0.5)
        qx, qy = np.meshgrid(np.linspace(-2.4, 2.4, 7), np.linspace(-2.4, 2.4, 7))
        gx, gy = g(qx, qy)
        norm = np.hypot(gx, gy) + 1e-9
        ax.quiver(qx, qy, -gx / norm, -gy / norm, color=ORANGE, width=0.007, scale=19, zorder=3)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_aspect("equal")
    for ax in axes[2:]:
        ax.set_xlabel("weight w₁")
    for ax in (axes[0], axes[2]):
        ax.set_ylabel("weight w₂")

    # minima of the third landscape: the deepest one (star) and the local ones (circles)
    ax = axes[2]
    for ca, cb, depth in wells:
        marker, size = ("*", 190) if depth == max(d for *_, d in wells) else ("o", 36)
        ax.scatter(ca, cb, marker=marker, s=size, color="white", edgecolor=INK, linewidth=1.0, zorder=6)
    # two gradient-descent runs from different starting points end in different minima
    for start, colour in (((-2.4, -1.3), VIOLET), ((0.3, -2.2), GREEN)):
        point = np.array(start, dtype=float)
        path = [point.copy()]
        for _ in range(300):
            point = point - 0.5 * np.array(hills_grad(*point))
            path.append(point.copy())
        path = np.array(path)
        ax.plot(path[:, 0], path[:, 1], color=colour, lw=2.2, zorder=5)
        ax.scatter(*path[0], color=colour, s=34, zorder=7, edgecolor="white", linewidth=1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)

    # the saddle: zero gradient in the centre, but not a minimum. A run that starts exactly on the
    # ridge (w2 = 0) gets stuck there; a run that starts a tiny bit beside it slides off.
    ax = axes[3]
    ax.scatter(0, 0, marker="D", s=46, color="white", edgecolor=INK, linewidth=1.0, zorder=6)
    for start, colour in (((2.4, 0.0), VIOLET), ((2.4, 0.08), GREEN)):
        point = np.array(start, dtype=float)
        path = [point.copy()]
        for _ in range(80):
            point = point - 0.15 * np.array(saddle_grad(*point))
            if np.abs(point).max() > lim:
                break
            path.append(point.copy())
        path = np.array(path)
        ax.plot(path[:, 0], path[:, 1], color=colour, lw=2.2, zorder=5)
        ax.scatter(*path[0], color=colour, s=34, zorder=7, edgecolor="white", linewidth=1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    fig.tight_layout()
    save(fig, f"{OUT}/loss_surface.png")


backprop_graph()
learning_rate()
loss_surface()
