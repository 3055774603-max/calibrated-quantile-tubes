"""Figures 7, 11, 14 and 15 of the manuscript, drawn from the stored result logs.

The style helpers are re-used from draw_v3.py so that every figure shares the same fonts,
palette and save conventions.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import numpy as np

import draw_v3 as dv

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ARR = json.loads((RES / "arrival_study.json").read_text(encoding="utf-8"))
C, INK, MUTE, W = dv.C, dv.INK, dv.MUTE, dv.W


def fig07_unreachable():
    """Episodes with no feasible wait-and-commit path under the frozen forecast."""
    methods = ["RAD", "WIDE"]
    labels = ["Expanded tube", "Radius 3"]
    vals = [dv.SUMMARY["forecast_infeasible"][m] for m in methods]
    # Wide single-row layout matching Figure 7 in the manuscript (axes ~5.04 x 1.48 in).
    fig, ax = plt.subplots(figsize=(6.5, 1.92))
    ax.bar([0, 1], vals, width=0.55, color=[C[m] for m in methods], zorder=3)
    for x, v in enumerate(vals):
        ax.text(x, v + 2.5, str(v), ha="center", fontsize=6.5, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_ylabel("Forecast-unreachable episodes", labelpad=7.0)
    ax.set_ylim(0, 150)
    ax.set_yticks(range(0, 151, 25))
    dv.grid(ax)
    # Explicit union bbox with the y-axis label extent prevents the top of a long ylabel
    # from being clipped by bbox_inches="tight" on short single-row figures.
    dpi = 600
    fig.set_dpi(dpi)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer)
    yl = ax.yaxis.label.get_window_extent(renderer)
    yl_box = Bbox.from_bounds(yl.x0 / dpi, yl.y0 / dpi, yl.width / dpi, yl.height / dpi)
    save_box = Bbox.union([tight, yl_box]).padded(0.07)
    dv.OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(dv.OUT / "fig07_unreachable.png", dpi=dpi, bbox_inches=save_box, facecolor="white", format="png")
    plt.close(fig)


def fig11_collision_commit():
    """Collision and timeout shares against commit length (Table 4 data)."""
    xs = [2, 4, 6]
    spec = [
        ("RAD", "Radial tube, re-calibrated", C["RAD"], "o"),
        ("ELLX", "Expanded ellipse", C["ELLX"], "D"),
        ("ELL", "Ellipse", C["ELL"], "^"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75))
    for ax, key, ylab, tag, ymax in (
        (axes[0], "collision", "Collision (%)", "a", 11.9),
        (axes[1], "timeout", "Timeout (%)", "b", 3.8),
    ):
        for m, label, color, mark in spec:
            ys = [100 * dv.V3["cac"][str(c)][m]["test"][key] for c in xs]
            ax.plot(xs, ys, color=color, marker=mark, ms=3.6, lw=1.2, label=label)
        ax.set_xlabel("Commit length (cells)")
        ax.set_ylabel(ylab)
        ax.set_xticks(xs)
        ax.set_ylim(-0.4, ymax)
        ax.set_yticks(range(0, 12, 2) if key == "collision" else range(0, 4, 1))
        dv.grid(ax)
        dv.tag(ax, tag, x=-0.30)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=6.3)
    fig.subplots_adjust(wspace=0.38, bottom=0.30)
    dv.save(fig, "fig11_collision_commit.png")


def fig14_arrival_schematic():
    """Schematic of the arrival-time shift experiment: step of crossing vs step of robot."""
    rows = [(-3, 2, "Early, shift \u22123"), (0, 1, "Design point, shift 0"), (3, 0, "Late, shift +3")]
    fig, ax = plt.subplots(figsize=(6.6, 2.09))
    for shift, y, label in rows:
        ax.plot([-0.4, 18.4], [y, y], color="#D9D9D9", lw=0.8, zorder=0)
        ax.plot(8, y, "s", color=C["RAD"], ms=5.6, zorder=3)
        ax.plot(8 + shift, y, "o", color=C["CV"], ms=5.8, zorder=3)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels([r[2] for r in rows])
    ax.set_xlim(-0.5, 18.5)
    ax.set_ylim(-0.55, 2.55)
    ax.set_xticks(range(0, 19, 2))
    ax.set_xlabel("Step")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [
        Line2D([0], [0], marker="s", ls="", color=C["RAD"], ms=6, label="Empty-aisle robot reaches cell 8"),
        Line2D([0], [0], marker="o", ls="", color=C["CV"], ms=6, label="Crosser occupies cell 8"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2, fontsize=6.3)
    dv.save(fig, "fig14_arrival_schematic.png")


def fig15_arrival_results():
    """Test success and collision when only the pedestrian arrival step changes."""
    shifts = [-3, -2, -1, 0, 1, 2, 3]
    series = [
        ("RAD", "Radial tube, re-calibrated", C["RAD"], "o", "-", False),
        ("RAD_frozen", "Radial tube, frozen \u03b1 = 1.4", C["RAD"], "o", "--", True),
        ("ELLX", "Expanded ellipse", C["ELLX"], "D", "-", False),
        ("ELL", "Ellipse", C["ELL"], "^", "-", False),
        ("RAW", "Unexpanded tube", C["RAW"], "s", "-", False),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.22, 3.05))
    for ax, key, ylab, tag, ylim in (
        (axes[0], "success", "Test success (%)", "a", (-6, 105)),
        (axes[1], "collision", "Collision (%)", "b", (-0.4, 12.4)),
    ):
        for m, label, color, mark, ls, hollow in series:
            ys = [100 * ARR[str(s)][m]["test"][key] for s in shifts]
            kw = dict(color=color, marker=mark, ms=3.4, lw=1.1, ls=ls, label=label)
            if hollow:
                kw.update(mfc="white", mew=1.0)
            ax.plot(shifts, ys, **kw)
        ax.axvline(0, color=MUTE, lw=0.6, ls=":")
        ax.set_xlabel("Arrival shift (steps)")
        ax.set_ylabel(ylab)
        ax.set_xticks(shifts)
        ax.set_ylim(*ylim)
        ax.set_yticks(range(0, 101, 20) if key == "success" else range(0, 13, 2))
        dv.grid(ax)
        dv.tag(ax, tag, x=-0.28)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03), fontsize=6.2)
    fig.subplots_adjust(wspace=0.42, bottom=0.38)
    dv.save(fig, "fig15_arrival_results.png")


def main():
    dv.style()
    fig07_unreachable()
    fig11_collision_commit()
    fig14_arrival_schematic()
    fig15_arrival_results()
    print("drew", dv.OUT)


if __name__ == "__main__":
    main()
