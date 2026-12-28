"""Plotting style helper for the P2 predictor study (fonts, palette, grid, saving).

Self-contained: importing this module does not read any result files.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

_INSTALLED_FONTS = {f.name for f in font_manager.fontManager.ttflist}
SANS_FONT = next(
    (name for name in ("Arial", "Liberation Sans", "DejaVu Sans") if name in _INSTALLED_FONTS),
    "DejaVu Sans",
)

INK = "#222222"
MUTE = "#8A8A8A"
GRID = "#E9E9E9"
C = {
    "RAD": "#0072B2",
    "RAW": "#56B4E9",
    "ELLX": "#6A3D9A",
    "ELL": "#009E73",
    "NEAR": "#CC79A7",
    "CV": "#E69F00",
    "WIDE": "#D55E00",
    "REACT": "#7F7F7F",
}
NAME = {
    "RAD": "Expanded tube",
    "RAW": "Unexpanded tube",
    "ELLX": "Expanded ellipse",
    "ELL": "Ellipse",
    "NEAR": "Radius 1",
    "CV": "Point",
    "WIDE": "Radius 3",
    "REACT": "Current cell",
}
MARK = {"RAD": "o", "RAW": "s", "ELLX": "D", "ELL": "^", "NEAR": "v", "CV": "P", "WIDE": "X", "REACT": "x"}


def style():
    plt.rcParams.update({
        "font.family": SANS_FONT,
        "font.size": 7,
        "axes.labelsize": 7.5,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.6,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.columnspacing": 1.0,
        "legend.handletextpad": 0.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": SANS_FONT,
        "mathtext.it": f"{SANS_FONT}:italic",
        "savefig.dpi": 600,
    })


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def tag(ax, text, x=-0.16, y=1.04):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left", color=INK)


def save_fig(fig, path, pad_inches=0.06):
    """Save figure with tight layout and clean white margins."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=pad_inches, facecolor="white")
    plt.close(fig)
