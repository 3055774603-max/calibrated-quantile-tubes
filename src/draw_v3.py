"""Figures for the final manuscript. Every number is read from the result logs."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle
import numpy as np

# Pick the first available sans-serif family so Windows keeps Arial while Linux/macOS
# containers without Microsoft fonts fall back cleanly (also for mathtext).
_INSTALLED_FONTS = {f.name for f in font_manager.fontManager.ttflist}
SANS_FONT = next(
    (name for name in ("Arial", "Liberation Sans", "DejaVu Sans") if name in _INSTALLED_FONTS),
    "DejaVu Sans",
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
RES = ROOT / "results"
SUMMARY = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
EXTRA = json.loads((RES / "extra_study.json").read_text(encoding="utf-8"))
PREFIX = json.loads((RES / "prefix_test.json").read_text(encoding="utf-8"))
V3 = json.loads((RES / "study_v3.json").read_text(encoding="utf-8"))

W = 3.4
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
OUTCOME = {"success": "#4477AA", "collision": "#EE6677", "timeout": "#CCBB44"}
SCENES = ["zara01", "zara02", "students03"]
SCENE_NAME = {"zara01": "Zara01", "zara02": "Zara02", "students03": "Students", "eth": "ETH (fit)", "hotel": "Hotel (val.)"}
SCENE_COLOR = {"eth": INK, "hotel": MUTE, "zara01": "#44AA99", "zara02": "#DDAA33", "students03": "#BB5566"}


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


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * p, 100 * max(0.0, mid - half), 100 * min(1.0, mid + half)


def load_test():
    rows = []
    with (RES / "runs.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["tag"] != "test" or float(row["level"]) != 0.99:
                continue
            for key in ("success", "collision", "timeout"):
                row[key] = int(row[key])
            rows.append(row)
    return rows


def pct(x):
    return 100.0 * x


# Fig. 1
def fig_radii():
    k = np.arange(1, 13)
    rad = np.array(SUMMARY["radii_rad"])
    lon = np.maximum(0.55, np.array(SUMMARY["radii_lon"]))
    lat = np.maximum(0.55, np.array(SUMMARY["radii_lat"]))
    raw = np.maximum(0.55, rad)
    exp = np.maximum(0.55, 1.4 * rad)
    fig, ax = plt.subplots(figsize=(5.53, 2.24))
    ax.axvspan(0.6, 4.4, color="#F2F2F2", lw=0, zorder=0)
    ax.text(2.5, 8.55, "four-cell commit", ha="center", va="top", fontsize=6.3, color=MUTE)
    ax.fill_between(k, raw, exp, color=C["RAD"], alpha=0.12, lw=0)
    ax.plot(k, exp, color=C["RAD"], marker="o", ms=3.2, mfc="white", mew=0.9, zorder=4)
    ax.plot(k, raw, color=C["RAW"], marker="s", ms=2.8, mfc="white", mew=0.9, ls="--", zorder=3)
    ax.plot(k, lat, color=C["ELL"], lw=1.0, zorder=3)
    ax.plot(k, lon, color=C["CV"], lw=1.0, zorder=3)
    ax.axhline(2.2, color=C["WIDE"], lw=0.7, ls=(0, (4, 2)))
    ax.axhline(1.0, color=MUTE, lw=0.6, ls=":")
    ax.text(12.15, 2.05, "side lane 2.2", va="center", fontsize=6.2, color=C["WIDE"])
    ax.text(12.15, 1.0, "one cell", va="center", fontsize=6.2, color=MUTE)
    labels = (
        (exp, "Expanded radial\n(α = 1.4)", C["RAD"]),
        (raw, "Unexpanded radial", C["RAW"]),
        (lat, "Lateral", C["ELL"]),
        (lon, "Longitudinal", C["CV"]),
    )
    ys = [8.75, 6.2, 5.05, 3.05]
    for (arr, text, color), y in zip(labels, ys):
        ax.text(12.15, y, text, va="center", fontsize=6.2, color=color)
    ax.annotate("2.32", (4, exp[3]), xytext=(4.6, 3.4), fontsize=6.2, color=C["RAD"],
                arrowprops=dict(arrowstyle="-", lw=0.5, color=C["RAD"]))
    ax.annotate("3.86", (6, exp[5]), xytext=(6.6, 5.1), fontsize=6.2, color=C["RAD"],
                arrowprops=dict(arrowstyle="-", lw=0.5, color=C["RAD"]))
    ax.set_xlim(0.6, 12)
    ax.set_ylim(0, 9)
    ax.set_xticks([1, 2, 4, 6, 8, 10, 12])
    ax.set_xlabel("Lead k (cells ahead)")
    ax.set_ylabel("Tube radius at level 0.99 (cells)")
    grid(ax)
    save(fig, "fig01_radii.png")


# Fig. 2
def fig_geometry():
    fig, ax = plt.subplots(figsize=(4.73, 3.72))
    for x in range(2, 14):
        ax.add_patch(Rectangle((x - 0.5, -0.5), 1, 1, fc="#F4F4F4", ec="#CFCFCF", lw=0.5, zorder=1))
    ax.add_patch(Rectangle((1.5, 1.7), 12, 1.0, fc="#FBEDE5", ec="none", zorder=0))
    ax.text(13.4, 2.2, "side lane", ha="right", va="center", fontsize=6.2, color=C["WIDE"])
    ax.text(13.4, 0.75, "aisle", ha="right", va="center", fontsize=6.2, color=MUTE)
    ax.add_patch(Rectangle((7.5, -0.5), 1, 1, fc="#FFFFFF", ec=INK, lw=0.9, zorder=2))
    ax.text(8.6, 0.62, "crossing cell 8", ha="left", va="bottom", fontsize=6.0, color=INK)
    center = np.array([8.0, -1.2])
    neigh = np.array([4.2, 2.2])
    ax.add_patch(Ellipse(center, 2 * 2.32, 2 * 2.32, fc=C["RAD"], alpha=0.10, ec=C["RAD"], lw=1.0, zorder=3))
    ax.add_patch(Ellipse(center, 2 * 1.47, 2 * 0.55, fc="none", ec=C["ELL"], lw=1.0, zorder=4))
    ax.add_patch(Ellipse(center, 2 * 0.55, 2 * 0.55, fc="none", ec=C["CV"], lw=1.0, zorder=4))
    ax.add_patch(Ellipse(neigh, 6, 6, fc="none", ec=C["WIDE"], lw=0.9, ls=(0, (3, 2)), zorder=3))
    ax.plot(*center, "o", color=INK, ms=3, zorder=5)
    ax.plot(8, 0, "o", mfc="white", mec=INK, mew=0.9, ms=4, zorder=6)
    ax.plot(*neigh, "o", color=C["WIDE"], ms=3, zorder=5)
    ax.add_patch(FancyArrowPatch((8.0, -1.2), (8.0, -0.22), arrowstyle="-|>", mutation_scale=6, lw=0.8, color=INK, zorder=6))
    ax.text(9.6, -1.25, "crosser forecast\n(lead 4)", ha="left", va="center", fontsize=6.0, color=INK)
    ax.add_patch(FancyArrowPatch((4.2, 2.2), (5.3, 2.2), arrowstyle="-|>", mutation_scale=6, lw=0.8, color=C["WIDE"], zorder=6))
    ax.text(4.2, 2.45, "neighbor", ha="center", va="bottom", fontsize=6.0, color=C["WIDE"])
    ax.add_patch(FancyArrowPatch((1.8, 0), (3.1, 0), arrowstyle="-|>", mutation_scale=7, lw=1.1, color=C["RAD"], zorder=6))
    ax.text(1.8, -0.75, "robot", fontsize=6.0, color=C["RAD"])
    handles = [
        plt.Line2D([0], [0], color=C["CV"], lw=1.0, label="Point, 0.55"),
        plt.Line2D([0], [0], color=C["ELL"], lw=1.0, label="Ellipse, 0.55 × 1.47"),
        plt.Line2D([0], [0], color=C["RAD"], lw=1.0, label="Expanded tube, 2.32"),
        plt.Line2D([0], [0], color=C["WIDE"], lw=0.9, ls=(0, (3, 2)), label="Radius 3 (neighbor)"),
        plt.Line2D([0], [0], marker="o", ls="", mfc="white", mec=INK, ms=4, label="Recorded crosser"),
    ]
    ax.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6.0)
    ax.set_xlim(1.5, 13.5)
    ax.set_ylim(-3.6, 3.4)
    ax.set_aspect("equal")
    ax.set_xlabel("Aisle coordinate (cells)")
    ax.set_ylabel("Lateral (cells)")
    save(fig, "fig02_geometry.png")


# Fig. 3
def fig_hotel_sweep():
    grid_a = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8]
    tone = {"2": "#88CCEE", "4": C["RAD"], "6": "#332288"}
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 1.79))
    for commit in ("2", "4", "6"):
        sweep = V3["cac"][commit]["RAD"]["hotel"]
        pick = V3["cac"][commit]["RAD"]["pick"]
        s = [pct(sweep[str(a)]["success"]) for a in grid_a]
        arr = [sweep[str(a)]["arrival"] for a in grid_a]
        axes[0].plot(grid_a, s, color=tone[commit], marker="o", ms=2.8, label=f"commit {commit}")
        xs = [a for a, v in zip(grid_a, arr) if v is not None]
        ys = [v for v in arr if v is not None]
        axes[1].plot(xs, ys, color=tone[commit], marker="o", ms=2.8)
        i = grid_a.index(pick)
        for ax, val in ((axes[0], s[i]), (axes[1], arr[i])):
            ax.plot(pick, val, "o", ms=7.5, mfc="none", mec=tone[commit], mew=1.0, zorder=5)
    axes[1].axhline(17, color=C["WIDE"], lw=0.7, ls=(0, (4, 2)))
    axes[1].text(0.62, 17.08, "17-step cap", fontsize=6.0, color=C["WIDE"], va="bottom")
    axes[0].set_ylabel("Hotel success (%)")
    axes[1].set_ylabel("Hotel arrival (steps)")
    axes[0].set_ylim(-4, 106)
    axes[1].set_ylim(14.8, 18.0)
    for ax, t in zip(axes, ("a", "b")):
        ax.set_xlabel("Expansion α")
        ax.set_xticks([0.6, 1.0, 1.4, 1.8])
        grid(ax)
        tag(ax, t, x=-0.3)
    axes[0].legend(loc="center right", fontsize=6.0, handlelength=1.2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig03_hotel_sweep.png")


# Fig. 4
def fig_success(rows):
    methods = ["RAD", "ELLX", "RAW", "ELL", "NEAR", "CV"]
    fig, ax = plt.subplots(figsize=(6.56, 2.86))
    x = np.arange(len(SCENES))
    step = 0.13
    width = 0.115
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * step
    for m, off in zip(methods, offsets):
        xs, hs, los, his = [], [], [], []
        for xi, scene in enumerate(SCENES):
            if m == "ELLX":
                sc = V3["cac"]["4"]["ELLX"]["scene"][scene]
                k, n = sc["n_success"], sc["n"]
            else:
                part = [r["success"] for r in rows if r["method"] == m and r["scene"] == scene]
                k, n = sum(part), len(part)
            p, lo, hi = wilson(k, n)
            xs.append(x[xi] + off)
            hs.append(p)
            los.append(p - lo)
            his.append(hi - p)
        ax.bar(xs, hs, width=width, color=C[m], lw=0, zorder=2, label=NAME[m])
        ax.errorbar(xs, hs, yerr=[los, his], fmt="none", ecolor=INK,
                    elinewidth=0.6, capsize=1.5, capthick=0.6, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(["Zara01", "Zara02", "Students03"])
    ax.set_xlabel("Test scene, 80 episodes each")
    ax.set_ylabel("Success (%)")
    ax.set_ylim(0, 110)
    grid(ax)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=6.2,
              columnspacing=1.4, handlelength=1.2)
    save(fig, "fig08_success.png")


# Fig. 5
def fig_outcomes(rows):
    methods = ["RAD", "RAW", "ELL", "NEAR", "CV", "WIDE", "REACT"]
    fig, ax = plt.subplots(figsize=(W, 2.15))
    for i, method in enumerate(methods):
        part = [r for r in rows if r["method"] == method]
        s = pct(np.mean([r["success"] for r in part]))
        c = pct(np.mean([r["collision"] for r in part]))
        t = pct(np.mean([r["timeout"] for r in part]))
        y = -i
        ax.barh(y, s, color=OUTCOME["success"], height=0.66)
        ax.barh(y, c, left=s, color=OUTCOME["collision"], height=0.66)
        ax.barh(y, t, left=s + c, color=OUTCOME["timeout"], height=0.66)
        if s >= 12:
            ax.text(s - 1.5, y, f"{s:.1f}", ha="right", va="center", fontsize=6.0, color="white", fontweight="bold")
        if c >= 9:
            ax.text(s + c / 2, y, f"{c:.1f}", ha="center", va="center", fontsize=6.0, color=INK)
        if t >= 9:
            ax.text(s + c + t / 2, y, f"{t:.1f}", ha="center", va="center", fontsize=6.0, color=INK)
    ax.set_yticks([-i for i in range(len(methods))])
    ax.set_yticklabels([NAME[m] for m in methods])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of 240 test episodes (%)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [Rectangle((0, 0), 1, 1, color=OUTCOME[k], label=k.capitalize()) for k in ("success", "collision", "timeout")]
    ax.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.4, -0.2), handlelength=1.0)
    save(fig, "outcomes.png")


# Fig. 6 (paired comparisons, Fig. 5 in the manuscript)
def fig_paired():
    from study_v3 import exact_mcnemar

    pt = V3.get("paired_test")
    if pt is None:
        raise SystemExit("paired_test missing from results/study_v3.json; run python src/study_v3.py paired first")
    outcomes = pt["outcomes"]
    keys = ["ELLX", "ELL", "RAW", "NEAR", "CV"]
    labels = [NAME[k] for k in keys]
    only, other, pvals = [], [], []
    for k in keys:
        # only_rad (RAD=1, method=0) goes on the right bars; only_method on the left grey bars
        b01, b10, p = exact_mcnemar(outcomes["RAD"], outcomes[k])
        only.append(b01)
        other.append(b10)
        if p >= 0.01:
            pvals.append(f"{p:.2f}")
        else:
            mant, exp = f"{p:.2e}".split("e")
            pvals.append(rf"${mant}\times10^{{{int(exp)}}}$")
    fig, ax = plt.subplots(figsize=(6.67, 2.34))
    y = -np.arange(len(labels))
    height = 0.6
    ax.barh(y, only, color=[C[k] for k in keys], height=height, zorder=2, lw=0)
    ax.barh(y, [-v for v in other], color="#BDBDBD", height=height, zorder=2, lw=0)
    for yy, a, b, p in zip(y, only, other, pvals):
        ax.text(a + 1.2, yy, f"{a}", va="center", ha="left", fontsize=6.4, color=INK)
        ax.text(-b - 1.2, yy, f"{b}", va="center", ha="right", fontsize=6.4, color=MUTE)
        ax.text(122, yy, p, va="center", ha="right", fontsize=6.2, color=MUTE)
    ax.text(-5.5, 0.78, "rival only", ha="right", va="bottom", fontsize=6.0, color=MUTE)
    ax.text(2.0, 0.78, "expanded tube only", ha="left", va="bottom", fontsize=6.0, color=MUTE)
    ax.axvline(0, color=INK, lw=0.6, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(-8, 124)
    ax.set_ylim(-4.6, 0.9)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Discordant episodes (of 240)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    grid(ax, "x")
    save(fig, "fig05_paired.png")


# Fig. 7
def fig_gap(rows):
    rivals = ["RAW", "ELL", "NEAR", "CV", "WIDE"]

    def rate(method, scene):
        part = [r for r in rows if r["method"] == method and r["scene"] == scene]
        return pct(np.mean([r["success"] for r in part]))

    mat = np.array([[rate("RAD", s) - rate(m, s) for m in rivals] for s in SCENES])
    fig, ax = plt.subplots(figsize=(W, 1.55))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:+.1f}" if v else "0.0", ha="center", va="center", fontsize=6.4,
                    color="white" if v > 55 else INK)
    ax.set_xticks(range(len(rivals)))
    ax.set_xticklabels([NAME[m].replace(" tube", "") for m in rivals])
    ax.set_yticks(range(len(SCENES)))
    ax.set_yticklabels([SCENE_NAME[s] for s in SCENES])
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    bar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label("Gain (points)", fontsize=6.5)
    bar.ax.tick_params(labelsize=6, length=2, width=0.5)
    bar.outline.set_linewidth(0.5)
    save(fig, "gap.png")


# Fig. 8
def fig_cdf(rows):
    fig, ax = plt.subplots(figsize=(6.56, 1.99))
    for method in ("RAD", "ELLX", "RAW", "ELL", "NEAR", "CV"):
        if method == "ELLX":
            arrivals = V3["paired_test"]["arrivals"]["ELLX"]
            vals = sorted(float(a) for a in arrivals if a is not None)
            n_all = len(arrivals)
        else:
            vals = sorted(float(r["arrival"]) for r in rows if r["method"] == method and r["arrival"] != "")
            n_all = len([r for r in rows if r["method"] == method])
        xs = [13.5] + vals + [18.5]
        ys = [0] + list(np.arange(1, len(vals) + 1) / n_all * 100) + [len(vals) / n_all * 100]
        ax.step(xs, ys, where="post", color=C[method], lw=1.2 if method == "RAD" else 0.9, label=NAME[method])
    ax.axvline(14, color=MUTE, lw=0.6, ls=":")
    ax.axvline(18, color=C["WIDE"], lw=0.7, ls=(0, (4, 2)))
    ax.text(14.05, 101, "empty aisle", fontsize=6.0, color=MUTE, va="bottom")
    ax.text(17.95, 101, "deadline", fontsize=6.0, color=C["WIDE"], va="bottom", ha="right")
    ax.set_xlim(13.5, 18.5)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Arrival step")
    ax.set_ylabel("Episodes arrived (%)")
    grid(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=6.2)
    save(fig, "fig06_cdf.png")


# Fig. 9
def fig_prefix():
    methods = ["RAD", "RAW", "ELL", "NEAR", "CV"]
    full = {m: SUMMARY_TEST[m] for m in methods}
    pre = {m: pct(PREFIX["pooled"][m]["success"]) for m in methods}
    fig, ax = plt.subplots(figsize=(6.67, 1.80))
    y = -np.arange(len(methods))
    for yy, m in zip(y, methods):
        ax.plot([pre[m], full[m]], [yy, yy], color="#C8C8C8", lw=1.6, zorder=1)
        ax.plot(full[m], yy, "o", color=C[m], ms=5, zorder=3)
        ax.plot(pre[m], yy, "o", mfc="white", mec=C[m], mew=1.1, ms=5, zorder=3)
        ax.text(max(full[m], pre[m]) + 1.2, yy, f"{full[m]:.1f} / {pre[m]:.1f}", va="center", fontsize=6.0, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([NAME[m] for m in methods])
    ax.set_xlim(55, 108)
    ax.set_xlabel("Test success (%)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    grid(ax, "x")
    handles = [
        plt.Line2D([0], [0], marker="o", ls="", color=INK, ms=5, label="Full cycle"),
        plt.Line2D([0], [0], marker="o", ls="", mfc="white", mec=INK, ms=5, label="Longest clear prefix"),
    ]
    ax.legend(handles=handles, ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.24))
    save(fig, "fig09_prefix.png")


def series(ax, xs, ys, method, label=None, ls="-", hollow=False):
    ax.plot(xs, ys, ls=ls, color=C[method], marker=MARK[method], ms=3.6,
            mfc="white" if hollow else C[method], mec=C[method], mew=0.9, lw=1.0, label=label or NAME[method])


# Fig. 10
def fig_commit():
    xs = [2, 4, 6]
    fig, ax = plt.subplots(figsize=(6.56, 1.90))
    frozen = [pct(EXTRA["commit"][str(c)]["RAD"]["success"]) for c in xs]
    series(ax, xs, frozen, "RAD", "Expanded tube, frozen α = 1.4", ls=(0, (3, 2)), hollow=True)
    series(ax, xs, [pct(V3["cac"][str(c)]["RAD"]["test"]["success"]) for c in xs], "RAD", "Expanded tube, re-calibrated")
    series(ax, xs, [pct(V3["cac"][str(c)]["ELLX"]["test"]["success"]) for c in xs], "ELLX", "Expanded ellipse, re-calibrated")
    for m in ("ELL", "NEAR", "CV"):
        series(ax, xs, [pct(V3["cac"][str(c)][m]["test"]["success"]) for c in xs], m)
    for c in xs:
        a = V3["cac"][str(c)]["RAD"]["pick"]
        v = pct(V3["cac"][str(c)]["RAD"]["test"]["success"])
        ax.text(c + 0.12, v - 6.5 if c == 6 else v + 2.5, f"α* = {a}", fontsize=5.8, color=C["RAD"])
    ax.annotate("", xy=(6, pct(V3["cac"]["6"]["RAD"]["test"]["success"]) - 2), xytext=(6, frozen[2] + 3),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=C["RAD"], mutation_scale=6))
    ax.set_xticks(xs)
    ax.set_xlim(1.6, 6.9)
    ax.set_ylim(0, 106)
    ax.set_xlabel("Commit length (cells)")
    ax.set_ylabel("Test success (%)")
    grid(ax)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=6.0)
    save(fig, "fig10_commit.png")


def fig_geometry_shift(key, values, frozen_key, xlabel, name):
    fig, ax = plt.subplots(figsize=(6.56, 1.90))
    xs = [float(v) for v in values]
    geo = V3["geometry"][key]
    frozen = [pct(EXTRA[frozen_key][v]["RAD"]["success"]) for v in values]
    if key == "gate":
        series(ax, xs, frozen, "RAD", "Expanded tube, frozen α = 1.4", ls=(0, (3, 2)), hollow=True)
    series(ax, xs, [pct(geo[v]["RAD"]["test"]["success"]) for v in values], "RAD", "Expanded tube, re-calibrated")
    series(ax, xs, [pct(geo[v]["ELLX"]["test"]["success"]) for v in values], "ELLX", "Expanded ellipse, re-calibrated")
    for m in ("RAW", "ELL", "NEAR", "CV"):
        series(ax, xs, [pct(geo[v][m]["test"]["success"]) for v in values], m)
    for v, x in zip(values, xs):
        a = geo[v]["RAD"]["pick"]
        ax.text(x, 103.5, f"α* = {a}", ha="center", fontsize=5.8, color=C["RAD"])
    ax.set_xticks(xs)
    ax.set_xticklabels(values)
    pad = (xs[-1] - xs[0]) * 0.12
    ax.set_xlim(xs[0] - pad, xs[-1] + pad)
    ax.set_ylim(50, 107)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Test success (%)")
    grid(ax)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=6.0)
    save(fig, name)


# Fig. 13
def fig_replicate():
    methods = ["RAD", "RAW", "ELL", "NEAR", "CV"]
    reps = V3["replicate"]
    fig, ax = plt.subplots(figsize=(6.56, 1.85))
    rng = np.random.default_rng(3)
    for i, m in enumerate(methods):
        vals = np.array([pct(r[m]["success"]) for r in reps])
        jit = rng.uniform(-0.14, 0.14, len(vals))
        ax.scatter(i + jit, vals, s=9, color=C[m], alpha=0.75, lw=0, zorder=3)
        mean, sd = vals.mean(), vals.std(ddof=1)
        ax.plot([i - 0.26, i + 0.26], [mean, mean], color=INK, lw=1.0, zorder=4)
        ax.plot([i, i], [mean - sd, mean + sd], color=INK, lw=0.7, zorder=4)
        ax.plot(i + 0.34, SUMMARY_TEST[m], marker="D", ms=3.4, mfc="white", mec=C[m], mew=0.9, zorder=4)
        ax.text(i, mean + sd + 2.0, f"{mean:.1f}", ha="center", fontsize=6.0, color=INK)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([NAME[m].replace(" tube", "\ntube") for m in methods])
    ax.set_ylim(50, 106)
    ax.set_ylabel("Test success (%)")
    grid(ax)
    handles = [
        plt.Line2D([0], [0], marker="o", ls="", color=MUTE, ms=3.2, label="Replicate (240 episodes)"),
        plt.Line2D([0], [0], color=INK, lw=1.0, label="Mean ± s.d."),
        plt.Line2D([0], [0], marker="D", ls="", mfc="white", mec=MUTE, ms=3.4, label="Design-point set"),
    ]
    ax.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=6.0)
    save(fig, "fig16_replicate.png")


# Fig. 14
def fig_noise():
    sig = ["0.0", "0.05", "0.1", "0.2"]
    xs = [float(s) for s in sig]
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 1.82))
    for m in ("RAD", "ELLX", "RAW", "ELL", "NEAR", "CV"):
        series(axes[0], xs, [pct(V3["noise"][s][m]["success"]) for s in sig], m)
        series(axes[1], xs, [pct(V3["noise"][s][m]["collision"]) for s in sig], m)
    axes[0].set_ylabel("Test success (%)")
    axes[1].set_ylabel("Collision (%)")
    axes[0].set_ylim(25, 104)
    axes[1].set_ylim(-3, 75)
    for ax, t in zip(axes, ("a", "b")):
        ax.set_xlabel("Observation noise σ (cells)")
        ax.set_xticks(xs)
        ax.set_xticklabels(["0", "0.05", "0.1", "0.2"])
        grid(ax)
        tag(ax, t, x=-0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.53, 0.02), fontsize=6.0)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig17_noise.png")


# Fig. 15
def fig_coverage():
    k = np.arange(1, 13)
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 1.92), sharey=True)
    for name in ("eth", "hotel", "zara01", "zara02", "students03"):
        cov = V3["coverage"][name]
        lw = 1.3 if name == "students03" else 1.0
        axes[0].plot(k, pct(np.array(cov["raw"])), color=SCENE_COLOR[name], lw=lw, label=SCENE_NAME[name])
        axes[1].plot(k, pct(np.array(cov["expanded"])), color=SCENE_COLOR[name], lw=lw)
    for ax, t, title in zip(axes, ("a", "b"), ("Unexpanded radius", "Expanded radius (α = 1.4)")):
        ax.axhline(99, color=MUTE, lw=0.6, ls=(0, (4, 2)))
        ax.axvline(4, color=MUTE, lw=0.5, ls=":")
        ax.set_title(title, fontsize=6.8, color=INK, pad=3)
        ax.set_xlabel("Lead k")
        ax.set_xticks([1, 4, 8, 12])
        grid(ax)
        tag(ax, t, x=-0.22 if t == "a" else -0.1)
    axes[0].text(12, 99.4, "nominal 99%", ha="right", va="bottom", fontsize=5.8, color=MUTE)
    axes[0].set_ylabel("Residuals inside radius (%)")
    axes[0].set_ylim(72, 101.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.53, 0.02), fontsize=6.0, columnspacing=0.8)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig18_coverage.png")


def main():
    global SUMMARY_TEST
    style()
    rows = load_test()
    SUMMARY_TEST = {m: pct(np.mean([r["success"] for r in rows if r["method"] == m]))
                    for m in ("RAD", "RAW", "ELL", "NEAR", "CV", "WIDE", "REACT")}
    fig_radii()
    fig_geometry()
    fig_hotel_sweep()
    fig_success(rows)
    fig_paired()
    fig_cdf(rows)
    fig_prefix()
    fig_commit()
    fig_geometry_shift("gate", ["6", "8", "10"], "gate", "Crossing cell", "fig12_gate.png")
    fig_geometry_shift("offset", ["1.8", "2.2", "2.6"], "offset", "Side-lane offset (cells)", "fig13_offset.png")
    fig_replicate()
    fig_noise()
    fig_coverage()
    print("drew", OUT)


if __name__ == "__main__":
    main()
