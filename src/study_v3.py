"""Third-round studies. Writes results/study_v3.json and never touches runs.csv or summary.json.

1. Commit-aware calibration: the Hotel rule re-selects the expansion for every commit length.
2. Calibration coverage of the lead-time radii on every scene.
3. Observation noise on the positions the predictors read (including expanded ellipse, α = 1.8).
4. Independent test replicates at fresh seeds.
5. Per-episode outcomes and exact McNemar tests at the design point (commit 4, level 0.99).
"""

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("exp", Path(__file__).resolve().parent / "run_experiment.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)

LEVEL = 0.99
GRID = (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8)
SCENES = ("zara01", "zara02", "students03")
KINDS = ("RAD", "RAW", "ELL", "NEAR", "CV")


def axes(kind, model, k, scale):
    kk = min(max(int(k), 1), e.HORIZON)
    if kind == "CV":
        return 0.55, 0.55
    if kind == "NEAR":
        return 1.0, 1.0
    if kind == "WIDE":
        return 3.0, 3.0
    if kind == "ELL":
        return max(0.55, model["lon"][LEVEL][kk - 1]), max(0.55, model["lat"][LEVEL][kk - 1])
    if kind == "ELLX":
        return (max(0.55, scale * model["lon"][LEVEL][kk - 1]),
                max(0.55, scale * model["lat"][LEVEL][kk - 1]))
    factor = scale if kind == "RAD" else 1.0
    r = max(0.55, factor * model["rad"][LEVEL][kk - 1])
    return r, r


def blocked(obs, t0, t, cell, k, kind, model, scale):
    index = t0 + t
    if index - 3 < 0 or index + 1 >= len(obs):
        return False
    vel = np.diff(obs[index - 3: index + 1], axis=0).mean(axis=0)
    speed = float(np.linalg.norm(vel))
    if speed < 0.15:
        fwd = np.array([1.0, 0.0])
    else:
        fwd = vel / speed
    side = np.array([-fwd[1], fwd[0]])
    rel = np.asarray(cell, dtype=float) - (obs[index] + vel * k)
    a, b = axes(kind, model, k, scale)
    return (float(rel @ fwd) / a) ** 2 + (float(rel @ side) / b) ** 2 <= 1.0


def rollout(sc, kind, model, scale=1.0, commit=4, tmax=18, noise=None):
    obs = noise if noise is not None else {"cross": sc["cross"], "neighbor": sc["neighbor"]}
    pos, t, t0 = 0, 0, sc["t0"]
    while t <= tmax:
        if pos == e.GOAL:
            return 1, 0, 0, t
        if (pos, 0) in e.occupants(sc, t):
            return 0, 1, 0, None
        step = min(commit, e.GOAL - pos)
        conflict = False
        for s in range(1, step + 1):
            cell = (pos + s, 0)
            if any(blocked(obs[key], t0, t, cell, s, kind, model, scale) for key in ("cross", "neighbor")):
                conflict = True
                break
        if conflict:
            t += 1
            continue
        for s in range(1, step + 1):
            pos += 1
            if (pos, 0) in e.occupants(sc, t + s):
                return 0, 1, 0, None
        t += step
    if pos == e.GOAL and t <= tmax:
        return 1, 0, 0, t
    return 0, 0, 1, None


def score(scs, kind, model, scale=1.0, commit=4, noises=None):
    rows = [rollout(s, kind, model, scale, commit, 18, None if noises is None else noises[i])
            for i, s in enumerate(scs)]
    succ = [r[3] for r in rows if r[0] == 1]
    n = len(rows)
    return {
        "n": n,
        "success": sum(r[0] for r in rows) / n,
        "collision": sum(r[1] for r in rows) / n,
        "timeout": sum(r[2] for r in rows) / n,
        "arrival": float(np.mean(succ)) if succ else None,
        "n_success": len(succ),
        "outcomes": [int(r[0]) for r in rows],
    }


def slim(res):
    return {k: v for k, v in res.items() if k != "outcomes"}


def exact_mcnemar(a, b):
    """Exact two-sided McNemar test (exact binomial test on discordant pairs, p = 0.5).

    Uses math.comb only (no SciPy dependency). Returns (only_a, only_b, p), where
    only_a counts paired outcomes (1, 0) and only_b counts (0, 1).
    """
    b01 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    b10 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return b01, b10, min(1.0, 2 * tail)


def choose(hotel, kind, model, commit):
    sweep = {}
    for a in GRID:
        sweep[a] = slim(score(hotel, kind, model, a, commit))
    best = max(v["success"] for v in sweep.values())
    keep = [a for a, v in sweep.items() if v["success"] == best and v["arrival"] is not None and v["arrival"] <= 17]
    if keep:
        pick = max(keep)
    else:
        tied = [a for a, v in sweep.items() if v["success"] == best]
        pick = min(tied, key=lambda a: (sweep[a]["arrival"] or 99, -a))
    return pick, {str(a): v for a, v in sweep.items()}


def residuals(seqs):
    out = [[] for _ in range(e.HORIZON)]
    for seq in seqs:
        disp = np.diff(seq, axis=0)
        for t in range(3, len(seq) - e.HORIZON - 1):
            vel = disp[t - 3: t].mean(axis=0)
            if float(np.linalg.norm(vel)) < 0.15:
                continue
            for k in range(1, e.HORIZON + 1):
                out[k - 1].append(float(np.linalg.norm(seq[t + k] - (seq[t] + vel * k))))
    return [np.asarray(v) for v in out]


def make_noise(scs, sigma, seed):
    rng = np.random.default_rng(seed)
    return [{key: s[key] + rng.normal(0.0, sigma, s[key].shape) for key in ("cross", "neighbor")} for s in scs]


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    e.download()
    tracks = {name: e.prepare(e.load_tracks(name)) for name in e.SOURCES}
    model = e.fit_quantiles(tracks["eth"])
    hotel = e.collect_scenarios(np.random.default_rng(e.SEED), tracks["hotel"], e.N_VAL)
    tests = {scene: e.collect_scenarios(np.random.default_rng(e.SEED + 1 + i), tracks[scene], e.N_TEST)
             for i, scene in enumerate(SCENES)}
    pooled = tests["zara01"] + tests["zara02"] + tests["students03"]
    path = ROOT / "results" / "study_v3.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    if stage in ("all", "check"):
        rad = score(pooled, "RAD", model, 1.4)
        print("CHECK RAD 1.4 commit4", rad["success"], rad["arrival"], flush=True)

    if stage in ("all", "cac"):
        cac = {}
        for commit in (2, 4, 6):
            cac[str(commit)] = {}
            for kind in ("RAD", "ELLX"):
                pick, sweep = choose(hotel, kind, model, commit)
                test = score(pooled, kind, model, pick, commit)
                per_scene = {sc: slim(score(tests[sc], kind, model, pick, commit)) for sc in SCENES}
                cac[str(commit)][kind] = {"pick": pick, "hotel": sweep, "test": slim(test), "scene": per_scene}
                print("CAC", commit, kind, "pick", pick, "hotel", sweep[str(pick)]["success"],
                      "test", round(test["success"], 4), test["collision"], test["arrival"], flush=True)
            for kind in ("RAW", "ELL", "NEAR", "CV"):
                cac[str(commit)][kind] = {"test": slim(score(pooled, kind, model, 1.0, commit))}
        report["cac"] = cac

    if stage in ("all", "coverage"):
        cov = {}
        for name in ("eth", "hotel") + SCENES:
            res = residuals(tracks[name])
            cov[name] = {
                "n_lead1": int(len(res[0])),
                "raw": [float(np.mean(res[k] <= model["rad"][LEVEL][k])) for k in range(e.HORIZON)],
                "expanded": [float(np.mean(res[k] <= 1.4 * model["rad"][LEVEL][k])) for k in range(e.HORIZON)],
                "q99": [float(np.quantile(res[k], 0.99)) for k in range(e.HORIZON)],
            }
            print("COV", name, [round(x, 3) for x in cov[name]["raw"][:6]], [round(x, 3) for x in cov[name]["expanded"][:6]], flush=True)
        report["coverage"] = cov

    if stage in ("all", "noise"):
        noise = {}
        # Noise positions nz are drawn once per sigma from the same seed and shared by all methods.
        # ELLX is the expanded ellipse at the design-point factor α = 1.8 (Table 7 caption).
        noise_scales = {"RAD": 1.4, "ELLX": 1.8, "RAW": 1.0, "ELL": 1.0, "NEAR": 1.0, "CV": 1.0}
        for sigma in (0.0, 0.05, 0.10, 0.20):
            nz = None if sigma == 0.0 else make_noise(pooled, sigma, e.SEED + 500)
            noise[str(sigma)] = {kind: slim(score(pooled, kind, model, noise_scales[kind], 4, nz))
                                 for kind in ("RAD", "ELLX", "RAW", "ELL", "NEAR", "CV")}
            print("NOISE", sigma, {k: round(v["success"], 3) for k, v in noise[str(sigma)].items()}, flush=True)
        report["noise"] = noise

    if stage in ("all", "replicate"):
        reps = []
        for r in range(5):
            group = []
            for i, scene in enumerate(SCENES):
                group += e.collect_scenarios(np.random.default_rng(e.SEED + 1000 + 10 * r + i), tracks[scene], e.N_TEST)
            row = {kind: slim(score(group, kind, model, 1.4 if kind == "RAD" else 1.0)) for kind in KINDS}
            reps.append(row)
            print("REP", r, {k: round(v["success"], 3) for k, v in row.items()}, flush=True)
        report["replicate"] = reps

    if stage in ("all", "paired"):
        paired_specs = (("RAD", 1.4), ("ELLX", 1.8), ("ELL", 1.0), ("RAW", 1.0), ("NEAR", 1.0), ("CV", 1.0))
        outcomes, arrivals = {}, {}
        for kind, scale in paired_specs:
            rolls = [rollout(sc, kind, model, scale, 4, 18, None) for sc in pooled]
            outcomes[kind] = [int(r[0]) for r in rolls]
            arrivals[kind] = [float(r[3]) if r[0] == 1 else None for r in rolls]
        mcnemar = {}
        for kind in ("ELLX", "ELL", "RAW", "NEAR", "CV"):
            b01, b10, p = exact_mcnemar(outcomes["RAD"], outcomes[kind])
            mcnemar[kind] = {"only_rad": b01, "only_method": b10, "n_discordant": b01 + b10, "p": p}
        report["paired_test"] = {
            "n": len(pooled),
            "level": LEVEL,
            "commit": 4,
            "scales": {kind: scale for kind, scale in paired_specs},
            "outcomes": outcomes,
            "arrivals": arrivals,
            "mcnemar": mcnemar,
        }
        print("PAIRED", {k: (v["only_rad"], v["only_method"], round(v["p"], 4)) for k, v in mcnemar.items()}, flush=True)

    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", path, flush=True)


if __name__ == "__main__":
    t = time.time()
    main()
    print("seconds", round(time.time() - t, 1))
