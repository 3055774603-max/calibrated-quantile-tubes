"""Plot the CV vs P2 predictor comparison from results/predictor_study.json.

Reads only the result JSON (never re-runs simulations) so the figure and JSON stay in sync.
Parameter notes (Hotel-selected alpha*) belong in the manuscript figure caption, not inside the canvas.
Run from package root:  python src/draw_predictor.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import plot_style as ps

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "predictor_study.json"
OUT_PATH = ROOT / "figures" / "fig19_predictor.png"

CONFIGS = ("RAD", "ELLX", "RAW", "ELL", "NEAR", "CV")
LABELS = (
    "Expanded tube",
    "Expanded ellipse",
    "Unexpanded tube",
    "Ellipse",
    "Radius 1",
    "Point",
)


def main() -> None:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    ps.style()

    cv_res = data["main_results"]["cv"]
    p2_res = data["main_results"]["quad"]

    x = np.arange(len(CONFIGS), dtype=float)
    width = 0.36
    color_cv = ps.C["RAW"]    # #56B4E9 light blue from project palette
    color_p2 = ps.C["RAD"]    # #0072B2 deep blue from project palette

    fig, axes = plt.subplots(1, 2, figsize=(6.56, 2.35))
    fig.subplots_adjust(top=0.86, bottom=0.25, left=0.07, right=0.99, wspace=0.27)

    panels = (
        (axes[0], "success_rate", "Success (%)", "a"),
        (axes[1], "collision_rate", "Collision (%)", "b"),
    )

    handles, legend_labels = [], []
    for ax, metric, ylabel, tag_text in panels:
        cv_vals = np.array([100.0 * cv_res[c]["summary"][metric] for c in CONFIGS], dtype=float)
        p2_vals = np.array([100.0 * p2_res[c]["summary"][metric] for c in CONFIGS], dtype=float)

        b1 = ax.bar(
            x - width / 2, cv_vals, width=width, color=color_cv,
            edgecolor="white", linewidth=0.4, zorder=3, label="CV predictor",
        )
        b2 = ax.bar(
            x + width / 2, p2_vals, width=width, color=color_p2,
            edgecolor="white", linewidth=0.4, zorder=3, label="P2 (quadratic)",
        )
        if metric == "success_rate":
            handles = [b1, b2]
            legend_labels = ["CV predictor", "P2 (quadratic)"]

        for bars, vals in ((b1, cv_vals), (b2, p2_vals)):
            for rect, v in zip(bars, vals):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    rect.get_height() + (1.5 if metric == "success_rate" else 0.5),
                    f"{round(float(v), 1):.1f}",
                    ha="center", va="bottom", fontsize=5.5, color=ps.INK, rotation=90,
                )

        if metric == "success_rate":
            ax.set_ylim(0, 114)
            ax.set_yticks(range(0, 101, 20))
        else:
            top = max(float(cv_vals.max()), float(p2_vals.max()))
            ax.set_ylim(0, max(20.0, np.ceil(top / 10.0) * 10.0 + 12.0))
            ax.set_yticks([0, 10, 20, 30, 40])

        ax.set_xlim(-0.6, len(CONFIGS) - 0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, fontsize=6.3, rotation=24, ha="right", rotation_mode="anchor")
        ax.set_ylabel(ylabel)
        ps.grid(ax, "y")
        ps.tag(ax, tag_text, x=-0.16, y=1.03)

    fig.legend(
        handles, legend_labels, loc="upper center", bbox_to_anchor=(0.53, 1.0),
        ncol=2, frameon=False, fontsize=7.0, handlelength=1.4, columnspacing=1.8,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ps.save_fig(fig, OUT_PATH, pad_inches=0.07)
    print(f"Wrote figure {OUT_PATH.relative_to(ROOT)} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
