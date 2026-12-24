"""Committed aisle passing with a lead-time radial quantile tube.

Quantiles are fit on ETH. The quantile level is chosen on Hotel.
UCY scenes are evaluated once at the chosen level.
"""

import csv
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
CELL_M = 0.45
HORIZON = 12
GATE = 8
GOAL = 14
COMMIT = 4
T_MAX = GOAL + COMMIT
OFFSET = 2.2
SIDE_CLEAR = 1.3
SEED = 20261114
LEVELS = (0.90, 0.95, 0.99)
METHODS = ("RAD", "RAW", "ELL", "CV", "WIDE", "NEAR", "REACT")
SCALES = (1.0, 1.2, 1.4, 1.6, 1.8)
N_VAL = 60
N_TEST = 80

SOURCES = {
    "eth": "https://raw.githubusercontent.com/crowdbotp/OpenTraj/master/datasets/ETH/seq_eth/obsmat.txt",
    "hotel": "https://raw.githubusercontent.com/crowdbotp/OpenTraj/master/datasets/ETH/seq_hotel/obsmat.txt",
    "zara01": "https://raw.githubusercontent.com/crowdbotp/OpenTraj/master/datasets/UCY/zara01/obsmat.txt",
    "zara02": "https://raw.githubusercontent.com/crowdbotp/OpenTraj/master/datasets/UCY/zara02/obsmat.txt",
    "students03": "https://raw.githubusercontent.com/crowdbotp/OpenTraj/master/datasets/UCY/students03/obsmat.txt",
}


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        dest = RAW / f"{name}.txt"
        if dest.exists() and dest.stat().st_size > 1000:
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            dest.write_bytes(resp.read())


def load_tracks(name):
    arr = np.loadtxt(RAW / f"{name}.txt")
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    frames = arr[:, 0]
    pids = arr[:, 1].astype(int)
    xy = np.stack([arr[:, 2], arr[:, 4]], axis=1)
    tracks = []
    for pid in np.unique(pids):
        sel = np.where(pids == pid)[0]
        order = sel[np.argsort(frames[sel])]
        fr = frames[order]
        pts = xy[order]
        start = 0
        for i in range(1, len(order) + 1):
            split = i == len(order) or (fr[i] - fr[i - 1]) > 20
            if split:
                piece = pts[start:i]
                if len(piece) >= 18:
                    tracks.append(piece.copy())
                start = i
    return tracks


def resample(pts, step=CELL_M):
    if len(pts) < 2:
        return None
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    if float(seg.sum()) < step * 16:
        return None
    out = [pts[0].copy()]
    acc = 0.0
    cursor = pts[0].copy()
    for i, dist in enumerate(seg):
        if dist < 1e-8:
            continue
        direction = (pts[i + 1] - pts[i]) / dist
        left = float(dist)
        while left + 1e-8 >= step - acc:
            need = step - acc
            cursor = cursor + direction * need
            out.append(cursor.copy())
            left -= need
            acc = 0.0
            if len(out) > 80:
                return np.asarray(out)
        cursor = cursor + direction * left
        acc += left
    if len(out) < 16:
        return None
    return np.asarray(out)


def prepare(tracks):
    ready = []
    for pts in tracks:
        seq = resample(pts)
        if seq is not None:
            ready.append(seq / CELL_M)
    return ready


def fit_quantiles(seqs):
    buckets = {key: [[] for _ in range(HORIZON)] for key in ("lon", "lat", "rad")}
    for seq in seqs:
        disp = np.diff(seq, axis=0)
        for t in range(3, len(seq) - HORIZON - 1):
            vel = disp[t - 3 : t].mean(axis=0)
            speed = float(np.linalg.norm(vel))
            if speed < 0.15:
                continue
            fwd = vel / speed
            side = np.array([-fwd[1], fwd[0]])
            origin = seq[t]
            for k in range(1, HORIZON + 1):
                err = seq[t + k] - (origin + vel * k)
                along = abs(float(err @ fwd))
                across = abs(float(err @ side))
                buckets["lon"][k - 1].append(along)
                buckets["lat"][k - 1].append(across)
                buckets["rad"][k - 1].append(float(np.hypot(along, across)))
    model = {"n": len(buckets["rad"][0]), "lon": {}, "lat": {}, "rad": {}}
    for level in LEVELS:
        for key in ("lon", "lat", "rad"):
            model[key][level] = np.array(
                [float(np.quantile(v, level)) if v else 0.5 for v in buckets[key]]
            )
    return model


def axes_for(kind, level, model, k, scale=1.0):
    kk = min(max(int(k), 1), HORIZON)
    if kind == "CV":
        return 0.55, 0.55
    if kind == "ELL":
        return max(0.55, float(model["lon"][level][kk - 1])), max(0.55, float(model["lat"][level][kk - 1]))
    if kind in ("RAD", "RAW"):
        factor = scale if kind == "RAD" else 1.0
        radius = max(0.55, float(model["rad"][level][kk - 1]) * factor)
        return radius, radius
    if kind == "WIDE":
        return 3.0, 3.0
    return 1.0, 1.0


def covers(center, point, fwd, side, kind, level, model, k, scale=1.0):
    rel = np.asarray(point, dtype=float) - np.asarray(center, dtype=float)
    along = float(rel @ fwd)
    across = float(rel @ side)
    long_axis, lat_axis = axes_for(kind, level, model, k, scale)
    return (along / long_axis) ** 2 + (across / lat_axis) ** 2 <= 1.0


def place_track(seq, index, origin_xy, heading):
    if index - 3 < 0 or index + 1 >= len(seq):
        return None
    vel = np.diff(seq[index - 3 : index + 1], axis=0).mean(axis=0)
    speed = float(np.linalg.norm(vel))
    if speed < 0.15:
        return None
    ang = np.arctan2(heading[1], heading[0]) - np.arctan2(vel[1], vel[0])
    c, s = np.cos(ang), np.sin(ang)
    rot = np.array([[c, -s], [s, c]])
    return origin_xy + (seq - seq[index]) @ rot.T


def build_scenario(crosser, neighbor):
    t0 = 4
    if len(crosser) < t0 + GATE + 8 or len(neighbor) < t0 + GOAL + 8:
        return None
    cross_world = place_track(crosser, t0 + GATE, np.array([float(GATE), 0.0]), np.array([0.0, 1.0]))
    neigh_world = place_track(neighbor, t0, np.array([0.0, OFFSET]), np.array([1.0, 0.0]))
    if cross_world is None or neigh_world is None:
        return None
    future = neigh_world[t0 : t0 + GOAL + 6]
    if len(future) == 0 or float(np.min(np.abs(future[:, 1]))) < SIDE_CLEAR:
        return None
    return {"t0": t0, "cross": cross_world, "neighbor": neigh_world}


def collect_scenarios(rng, seqs, n_target):
    scenarios = []
    tries = 0
    while len(scenarios) < n_target and tries < n_target * 40:
        tries += 1
        crosser = seqs[int(rng.integers(0, len(seqs)))]
        neighbor = seqs[int(rng.integers(0, len(seqs)))]
        scenario = build_scenario(crosser, neighbor)
        if scenario is not None:
            scenarios.append(scenario)
    print("built", len(scenarios), "tries", tries, flush=True)
    return scenarios


def occupants(scenario, t):
    cells = set()
    for key in ("cross", "neighbor"):
        index = scenario["t0"] + t
        world = scenario[key]
        if index < 0 or index >= len(world):
            continue
        point = world[index]
        cells.add((int(np.rint(point[0])), int(np.rint(point[1]))))
    return cells


def predicted_block(world, t0, t, cell, k, kind, level, model, scale=1.0):
    index = t0 + t
    if index - 3 < 0 or index + 1 >= len(world):
        return False
    vel = np.diff(world[index - 3 : index + 1], axis=0).mean(axis=0)
    speed = float(np.linalg.norm(vel))
    if speed < 0.15:
        fwd = np.array([1.0, 0.0])
        side = np.array([0.0, 1.0])
    else:
        fwd = vel / speed
        side = np.array([-fwd[1], fwd[0]])
    center = world[index] + vel * k
    return covers(center, np.array(cell, dtype=float), fwd, side, kind, level, model, k, scale)


def rollout(scenario, kind, level, model, scale=1.0, trace=None):
    pos = 0
    t = 0
    t0 = scenario["t0"]
    started = time.perf_counter()
    if trace is not None:
        trace.append((t, pos))
    while t <= T_MAX:
        if pos == GOAL:
            return _outcome(1, 0, 0, t, started)
        if (pos, 0) in occupants(scenario, t):
            return _outcome(0, 1, 0, "", started)
        step = min(COMMIT, GOAL - pos)
        conflict = False
        if kind == "REACT":
            now = occupants(scenario, t)
            conflict = any((pos + s, 0) in now for s in range(1, step + 1))
        else:
            for s in range(1, step + 1):
                cell = (pos + s, 0)
                for key in ("cross", "neighbor"):
                    if predicted_block(scenario[key], t0, t, cell, s, kind, level, model, scale):
                        conflict = True
                        break
                if conflict:
                    break
        if conflict:
            t += 1
            if trace is not None:
                trace.append((t, pos))
            continue
        for s in range(1, step + 1):
            pos += 1
            if trace is not None:
                trace.append((t + s, pos))
            if (pos, 0) in occupants(scenario, t + s):
                return _outcome(0, 1, 0, "", started)
        t += step
    if pos == GOAL and t <= T_MAX:
        return _outcome(1, 0, 0, t, started)
    return _outcome(0, 0, 1, "", started)


def _outcome(success, collision, timeout, arrival, started):
    return {
        "success": success,
        "collision": collision,
        "timeout": timeout,
        "arrival": arrival,
        "plan_time": time.perf_counter() - started,
    }


def evaluate(scenarios, level, model, tag, scene, scale=1.0):
    rows = []
    for i, scenario in enumerate(scenarios):
        for method in METHODS:
            outcome = rollout(scenario, method, level, model, scale if method == "RAD" else 1.0)
            rows.append(
                {
                    "tag": tag,
                    "scene": scene,
                    "scenario_id": i,
                    "level": level,
                    "method": method,
                    **outcome,
                }
            )
    return rows


def summarize(rows, method, level=None):
    subset = [r for r in rows if r["method"] == method and (level is None or r["level"] == level)]
    n = len(subset)
    arrivals = [float(r["arrival"]) for r in subset if r["arrival"] != ""]
    return {
        "n": n,
        "success_rate": float(np.mean([r["success"] for r in subset])) if n else None,
        "collision_rate": float(np.mean([r["collision"] for r in subset])) if n else None,
        "timeout_rate": float(np.mean([r["timeout"] for r in subset])) if n else None,
        "mean_arrival": float(np.mean(arrivals)) if arrivals else None,
        "n_arrival": len(arrivals),
        "mean_plan_time": float(np.mean([r["plan_time"] for r in subset])) if n else None,
    }


def sweep_scales(scenarios, level, model):
    records = []
    for scale in SCALES:
        rows = [rollout(scenario, "RAD", level, model, scale) for scenario in scenarios]
        arrivals = [float(row["arrival"]) for row in rows if row["arrival"] != ""]
        records.append(
            {
                "scale": scale,
                "n": len(rows),
                "success_rate": float(np.mean([row["success"] for row in rows])),
                "collision_rate": float(np.mean([row["collision"] for row in rows])),
                "timeout_rate": float(np.mean([row["timeout"] for row in rows])),
                "mean_arrival": float(np.mean(arrivals)) if arrivals else None,
                "max_arrival": float(np.max(arrivals)) if arrivals else None,
            }
        )
        print(
            "SCALE",
            scale,
            round(records[-1]["success_rate"], 3),
            None if records[-1]["mean_arrival"] is None else round(records[-1]["mean_arrival"], 3),
            flush=True,
        )
    cap = T_MAX - 1
    best_success = max(item["success_rate"] for item in records)
    eligible = [
        item
        for item in records
        if item["success_rate"] == best_success and item["mean_arrival"] is not None and item["mean_arrival"] <= cap
    ]
    if not eligible:
        eligible = [item for item in records if item["success_rate"] == best_success]
    chosen = max(eligible, key=lambda item: item["scale"])
    return chosen["scale"], records


def choose_level(rows):
    best = None
    for level in LEVELS:
        radial = summarize(rows, "RAD", level)
        others = {method: summarize(rows, method, level) for method in METHODS}
        score = (radial["success_rate"], -(radial["mean_arrival"] or T_MAX))
        print(
            "VAL",
            level,
            {method: round(others[method]["success_rate"], 3) for method in METHODS},
            "arr",
            None if radial["mean_arrival"] is None else round(radial["mean_arrival"], 2),
            flush=True,
        )
        if best is None or score > best[0]:
            best = (score, level)
    return best[1]


def save_rows(path, rows):
    fields = ["tag", "scene", "scenario_id", "level", "method", "success", "collision", "timeout", "arrival", "plan_time"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def forecast_infeasible(scenarios, kind, level, model, scale=1.0):
    rejected = 0
    for scenario in scenarios:
        t0 = scenario["t0"]
        forecasts = []
        usable = True
        for key in ("cross", "neighbor"):
            world = scenario[key]
            index = t0
            if index - 3 < 0 or index + 1 >= len(world):
                usable = False
                break
            vel = np.diff(world[index - 3 : index + 1], axis=0).mean(axis=0)
            forecasts.append((world[index], vel))
        if not usable:
            rejected += 1
            continue
        pos = 0
        t = 0
        reached = False
        while t <= T_MAX:
            if pos == GOAL:
                reached = True
                break
            step = min(COMMIT, GOAL - pos)
            conflict = False
            if kind == "REACT":
                for s in range(1, step + 1):
                    for origin, vel in forecasts:
                        point = origin + vel * t
                        if (int(np.rint(point[0])), int(np.rint(point[1]))) == (pos + s, 0):
                            conflict = True
            else:
                for s in range(1, step + 1):
                    cell = np.array([pos + s, 0.0])
                    for origin, vel in forecasts:
                        speed = float(np.linalg.norm(vel))
                        if speed < 0.15:
                            fwd = np.array([1.0, 0.0])
                            side = np.array([0.0, 1.0])
                        else:
                            fwd = vel / speed
                            side = np.array([-fwd[1], fwd[0]])
                        if covers(origin + vel * (t + s), cell, fwd, side, kind, level, model, s, scale):
                            conflict = True
                            break
                    if conflict:
                        break
            if conflict:
                t += 1
                continue
            pos += step
            t += step
        if not reached:
            rejected += 1
    return rejected


def pack(rows, level):
    return {method: summarize(rows, method, level) for method in METHODS}


def main():
    download()
    tracks = {name: prepare(load_tracks(name)) for name in SOURCES}
    print({name: len(seqs) for name, seqs in tracks.items()}, flush=True)
    model = fit_quantiles(tracks["eth"])
    print("quantile samples", model["n"], flush=True)
    val_scenarios = collect_scenarios(np.random.default_rng(SEED), tracks["hotel"], N_VAL)
    val_rows = []
    for level in LEVELS:
        val_rows.extend(evaluate(val_scenarios, level, model, "val", "hotel"))
    level = choose_level(val_rows)
    scale, sweep = sweep_scales(val_scenarios, level, model)
    print("selected", level, "scale", scale, flush=True)
    test_rows = []
    test_scenarios = []
    for offset, scene in enumerate(("zara01", "zara02", "students03")):
        scenarios = collect_scenarios(np.random.default_rng(SEED + 1 + offset), tracks[scene], N_TEST)
        test_scenarios.extend(scenarios)
        test_rows.extend(evaluate(scenarios, level, model, "test", scene, scale))
    rows = val_rows + test_rows
    OUT.mkdir(parents=True, exist_ok=True)
    save_rows(OUT / "runs.csv", rows)
    summary = {
        "seed": SEED,
        "selected_level": level,
        "selected_scale": scale,
        "arrival_cap": T_MAX - 1,
        "scales": list(SCALES),
        "scale_sweep": sweep,
        "horizon": HORIZON,
        "gate": GATE,
        "goal": GOAL,
        "commit": COMMIT,
        "t_max": T_MAX,
        "offset": OFFSET,
        "side_clear": SIDE_CLEAR,
        "cell_size_m": CELL_M,
        "wide_radius": 3.0,
        "near_radius": 1.0,
        "point_radius": 0.55,
        "forecast_infeasible": {
            m: forecast_infeasible(test_scenarios, m, level, model, scale if m == "RAD" else 1.0) for m in METHODS
        },
        "quantile_samples": int(model["n"]),
        "track_counts": {name: len(seqs) for name, seqs in tracks.items()},
        "radii_lon": model["lon"][level].round(4).tolist(),
        "radii_lat": model["lat"][level].round(4).tolist(),
        "radii_rad": model["rad"][level].round(4).tolist(),
        "validation": pack(val_rows, level),
        "test": pack(test_rows, level),
        "test_by_scene": {scene: pack([r for r in test_rows if r["scene"] == scene], level) for scene in ("zara01", "zara02", "students03")},
        "n_val": len(val_scenarios),
        "n_test": len({(r["scene"], r["scenario_id"]) for r in test_rows}),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["test"], indent=2), flush=True)
    print(json.dumps(summary["test_by_scene"], indent=2), flush=True)


if __name__ == "__main__":
    main()
