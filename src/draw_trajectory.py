"""Trajectory illustration on one held-out episode (Zara02, episode 42).

Panel: the expanded tube waits one step at cell 0 (side-lane neighbour) and two steps at
cell 4 (crosser forecast covers cells 7 and 8), then passes cell 8 at step 11.  The
unexpanded tube leaves at step 0, reaches cell 8 at step 8, the step at which the crosser
occupies that cell, and collides.  The episode is deterministic (seed 20261116).
"""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

_INSTALLED_FONTS = {f.name for f in font_manager.fontManager.ttflist}
SANS_FONT = next(
    (name for name in ("Arial", "Liberation Sans", "DejaVu Sans") if name in _INSTALLED_FONTS),
    "DejaVu Sans",
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
spec = importlib.util.spec_from_file_location("exp", Path(__file__).resolve().parent / "run_experiment.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)

LEVEL = 0.99
INK = "#222222"
MUTE = "#8A8A8A"
C = {"RAD": "#0072B2", "RAW": "#56B4E9", "WIDE": "#D55E00", "COLL": "#EE6677"}
SCENE, EPISODE = "zara02", 42


def style():
    plt.rcParams.update({
        "font.family": SANS_FONT,
        "font.size": 7,
        "axes.labelsize": 7.5,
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
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.columnspacing": 1.0,
        "legend.handletextpad": 0.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 600,
    })


def main():
    e.download()
    tracks = {name: e.prepare(e.load_tracks(name)) for name in e.SOURCES}
    model = e.fit_quantiles(tracks["eth"])
    offset = ("zara01", "zara02", "students03").index(SCENE)
    episode = e.collect_scenarios(np.random.default_rng(e.SEED + 1 + offset), tracks[SCENE], e.N_TEST)[EPISODE]

    trace_rad, trace_raw = [], []
    rad = e.rollout(episode, "RAD", LEVEL, model, 1.4, trace=trace_rad)
    raw = e.rollout(episode, "RAW", LEVEL, model, 1.0, trace=trace_raw)
    assert rad["success"] == 1 and rad["arrival"] == 17, rad
    assert raw["collision"] == 1, raw

    t0 = episode["t0"]
    style()
    fig, ax = plt.subplots(figsize=(6.3, 2.35))

    # aisle strip and crossing cell
    for x in range(0, 15):
        ax.add_patch(Rectangle((x - 0.5, -0.5), 1, 1, fc="#F4F4F4", ec="#CFCFCF", lw=0.5, zorder=1))
    ax.add_patch(Rectangle((7.5, -0.5), 1, 1, fc="#FFFFFF", ec=INK, lw=0.9, zorder=2))
    # side lane
    ax.add_patch(Rectangle((-0.5, 1.7), 15.5, 1.0, fc="#FBEDE5", ec="none", zorder=0))
    ax.text(14.85, 1.93, "side lane", ha="right", va="center", fontsize=6.2, color=C["WIDE"])
    ax.text(14.85, 0.68, "aisle", ha="right", va="center", fontsize=6.2, color=MUTE)

    # neighbour path
    ts = np.arange(0, 16)
    nx = np.array([episode["neighbor"][t0 + t][0] for t in ts])
    ny = np.array([episode["neighbor"][t0 + t][1] for t in ts])
    ax.plot(nx, ny, color=C["WIDE"], lw=0.9, zorder=3)
    ax.plot(nx, ny, "o", color=C["WIDE"], ms=2.2, zorder=3)
    ax.text(11.8, 2.78, "neighbour", ha="center", va="bottom", fontsize=6.0, color=C["WIDE"])

    # crosser path (steps 5..10 shown)
    ts = np.arange(5, 11)
    cx = np.array([episode["cross"][t0 + t][0] for t in ts])
    cy = np.array([episode["cross"][t0 + t][1] for t in ts])
    ax.plot(cx, cy, color=INK, lw=0.9, zorder=4)
    ax.plot(cx, cy, "o", color=INK, ms=2.4, zorder=4)
    ax.text(6.55, -1.25, "crosser", ha="right", va="center", fontsize=6.0, color=INK)

    # robot paths
    y_rad, y_raw = -0.19, 0.19
    ax.plot([0, 14], [y_rad, y_rad], color=C["RAD"], lw=1.5, zorder=5, solid_capstyle="round")
    ax.plot([0, 8], [y_raw, y_raw], color=C["RAW"], lw=1.4, ls=(0, (3, 1.6)), zorder=5)
    ax.add_patch(FancyArrowPatch((10.2, y_rad), (11.4, y_rad), arrowstyle="-|>", mutation_scale=6,
                                 lw=1.0, color=C["RAD"], zorder=6))
    for xw in (0, 4):
        ax.plot(xw, y_rad, "o", mfc="white", mec=C["RAD"], mew=1.0, ms=4.4, zorder=6)
    ax.plot(8, 0, "X", color=C["COLL"], ms=7.5, zorder=7)

    # annotations
    ax.annotate("wait 2 steps", xy=(4, y_rad - 0.05), xytext=(4.0, -1.02), ha="center", va="center",
                fontsize=6.0, color=C["RAD"], arrowprops=dict(arrowstyle="-", lw=0.5, color=C["RAD"], shrinkA=1, shrinkB=2))
    ax.annotate("collision, step 8", xy=(8.15, 0.1), xytext=(9.15, -1.02), ha="left", va="center",
                fontsize=6.0, color=C["COLL"], arrowprops=dict(arrowstyle="-", lw=0.5, color=C["COLL"], shrinkA=1, shrinkB=2))
    ax.text(8.0, 0.74, "crossing cell 8", ha="left", va="bottom", fontsize=5.8, color=INK)

    handles = [
        plt.Line2D([0], [0], color=C["RAD"], lw=1.5, label="Expanded tube, α = 1.4"),
        plt.Line2D([0], [0], color=C["RAW"], lw=1.4, ls=(0, (3, 1.6)), label="Unexpanded tube, α = 1.0"),
        plt.Line2D([0], [0], color=INK, lw=0.9, marker="o", ms=2.4, label="Crosser"),
        plt.Line2D([0], [0], color=C["WIDE"], lw=0.9, label="Neighbour"),
        plt.Line2D([0], [0], marker="X", ls="", color=C["COLL"], ms=6.5, label="Collision"),
    ]
    ax.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.30), fontsize=6.2)

    ax.set_xlim(-0.9, 14.9)
    ax.set_ylim(-1.65, 2.95)
    ax.set_aspect("equal")
    ax.set_xticks(range(0, 15, 2))
    ax.set_yticks([-1, 0, 1, 2])
    ax.set_xlabel("Aisle coordinate (cells)")
    ax.set_ylabel("Lateral (cells)")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig04_trajectory.png", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print("saved", OUT / "fig04_trajectory.png")


if __name__ == "__main__":
    main()
