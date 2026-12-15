"""Plot helpers for the notebooks. Presentation only: no data logic lives here.

Colours are the first three slots of the dataviz reference palette (blue, orange, aqua),
checked with its validator on a white surface. Orange and aqua are below 3:1 contrast on
white, so charts label values directly instead of relying on colour alone.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.ticker import FuncFormatter

NORMAL = "#257de0"      # normal transactions
LAUNDERING = "#f47230"  # laundering transactions
THIRD = "#00b894"
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def setup_style() -> None:
    """One consistent, quiet chart style for the whole notebook."""
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.dpi": 100, "savefig.dpi": 100, "figure.figsize": (9, 4),
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 12, "legend.frameon": False,
    })


def human(x: float, _pos: int | None = None) -> str:
    """1_234_567 -> '1.2M', 207_382 -> '207K', 42 -> '42'."""
    ax = abs(x)
    if ax >= 1e9:
        return f"{x / 1e9:g}B"
    if ax >= 1e6:
        return f"{x / 1e6:.3g}M"
    if ax >= 1e3:
        return f"{x / 1e3:.3g}K"
    return f"{x:g}"


human_formatter = FuncFormatter(human)


def layout_nodes(edges: list[tuple[str, str]]) -> dict[str, tuple[float, float]]:
    """Node positions: one hub on the left/right for fan-out/fan-in shapes, else a circle."""
    senders = list(dict.fromkeys(u for u, _ in edges))
    receivers = list(dict.fromkeys(v for _, v in edges))
    nodes = list(dict.fromkeys(senders + receivers))

    def column(names: list[str], x: float) -> dict[str, tuple[float, float]]:
        n = len(names)
        return {k: (x, 0.0 if n == 1 else 1.0 - 2.0 * i / (n - 1)) for i, k in enumerate(names)}

    if len(senders) == 1 and len(receivers) > 1:   # fan-out
        return {**column(senders, 0.0), **column(receivers, 1.0)}
    if len(receivers) == 1 and len(senders) > 1:   # fan-in
        return {**column(senders, 0.0), **column(receivers, 1.0)}
    n = len(nodes)
    return {k: (math.cos(2 * math.pi * i / n + math.pi / 2),
                math.sin(2 * math.pi * i / n + math.pi / 2)) for i, k in enumerate(nodes)}


def draw_pattern(ax, rows: list[list[str]], title: str) -> None:
    """Draw one laundering attempt. Accounts become letters; arrows are numbered by time."""
    ordered = sorted(rows, key=lambda r: r[0])           # timestamps sort as text (yyyy/MM/dd)
    key = lambda bank, acct: f"{bank}/{acct}"            # noqa: E731
    pairs = [(key(r[1], r[2]), key(r[3], r[4])) for r in ordered]
    pos = layout_nodes(pairs)
    names = {k: chr(ord("A") + i) for i, k in enumerate(pos)} if len(pos) <= 26 else {
        k: str(i + 1) for i, k in enumerate(pos)}
    seen: dict[tuple[str, str], int] = {}
    for i, (u, v) in enumerate(pairs, start=1):
        k = seen.get((u, v), 0)
        seen[(u, v)] = k + 1
        rad = 0.0 if k == 0 else 0.25 * k
        ax.add_patch(FancyArrowPatch(pos[u], pos[v], arrowstyle="-|>", mutation_scale=11,
                                     connectionstyle=f"arc3,rad={rad}", color=LAUNDERING,
                                     linewidth=1.3, shrinkA=11, shrinkB=11, zorder=2))
        mx, my = (pos[u][0] + pos[v][0]) / 2, (pos[u][1] + pos[v][1]) / 2
        ax.text(mx, my, str(i), fontsize=7.5, color=INK, ha="center", va="center", zorder=4,
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none"})
    for k, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), 0.085, fc=NORMAL, ec="white", linewidth=1.5, zorder=3))
        ax.text(x, y, names[k], color="white", fontsize=8, ha="center", va="center",
                fontweight="bold", zorder=5)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11, loc="left")
