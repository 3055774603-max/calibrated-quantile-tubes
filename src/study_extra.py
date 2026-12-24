"""Extra studies that do not overwrite results/runs.csv.

Hotel chooses whether a longest-feasible-prefix rule is kept.
The frozen tube is then scored on commit length, gate index, and side-lane offset.
The longest clear prefix is scored on the same test episodes.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("exp", Path(__file__).resolve().parent / "run_experiment.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)


def occupants(scenario, t):
    return e.occupants(scenario, t)


def rollout_flex(scenario, kind, level, model, scale=1.0, commit=4, tmax=18, prefix=False):
    pos = 0
    t = 0
    t0 = scenario["t0"]
    goal = e.GOAL
    while t <= tmax:
        if pos == goal:
            return 1, 0, 0, t
        if (pos, 0) in occupants(scenario, t):
            return 0, 1, 0, None
        step = min(commit, goal - pos)
        lengths = range(step, 0, -1) if prefix else (step,)
        chosen = 0
        for m in lengths:
            conflict = False
            if kind == "REACT":
                now = occupants(scenario, t)
                conflict = any((pos + s, 0) in now for s in range(1, m + 1))
            else:
                for s in range(1, m + 1):
                    cell = (pos + s, 0)
                    for key in ("cross", "neighbor"):
                        if e.predicted_block(scenario[key], t0, t, cell, s, kind, level, model, scale):
                            conflict = True
                            break
                    if conflict:
                        break
            if not conflict:
                chosen = m
                break
        if chosen == 0:
            t += 1
            continue
        for s in range(1, chosen + 1):
            pos += 1
            if (pos, 0) in occupants(scenario, t + s):
                return 0, 1, 0, None
        t += chosen
    if pos == goal and t <= tmax:
        return 1, 0, 0, t
    return 0, 0, 1, None


def score(scenarios, kind, level, model, scale, commit=4, tmax=18, prefix=False):
    rows = [rollout_flex(s, kind, level, model, scale, commit, tmax, prefix) for s in scenarios]
    succ = [r for r in rows if r[0] == 1]
    n = len(rows)
    arrival = sum(r[3] for r in succ) / len(succ) if succ else None
    return {
        "n": n,
        "success": sum(r[0] for r in rows) / n,
        "collision": sum(r[1] for r in rows) / n,
        "timeout": sum(r[2] for r in rows) / n,
        "arrival": arrival,
        "n_success": len(succ),
    }


def main():
    e.download()
    tracks = {name: e.prepare(e.load_tracks(name)) for name in e.SOURCES}
    model = e.fit_quantiles(tracks["eth"])
    level = 0.99
    scale = 1.4
    hotel = e.collect_scenarios(np.random.default_rng(e.SEED), tracks["hotel"], e.N_VAL)
    tests = {}
    for offset, scene in enumerate(("zara01", "zara02", "students03")):
        tests[scene] = e.collect_scenarios(np.random.default_rng(e.SEED + 1 + offset), tracks[scene], e.N_TEST)
    pooled = tests["zara01"] + tests["zara02"] + tests["students03"]

    report = {"hotel_prefix": {}, "reproduce": {}, "commit": {}, "gate": {}, "offset": {}}
    for name, prefix, commit in (("full", False, 4), ("prefix", True, 4), ("commit2", False, 2), ("commit6", False, 6)):
        report["hotel_prefix"][name] = {
            method: score(hotel, method, level, model, scale if method == "RAD" else 1.0, commit, 18, prefix)
            for method in ("RAD", "ELL", "NEAR", "CV")
        }
        print("HOTEL", name, {m: round(report["hotel_prefix"][name][m]["success"], 3) for m in report["hotel_prefix"][name]}, flush=True)

    report["reproduce"]["RAD"] = score(pooled, "RAD", level, model, scale)
    report["reproduce"]["ELL"] = score(pooled, "ELL", level, model, 1.0)
    print("REPRO", report["reproduce"]["RAD"]["success"], report["reproduce"]["ELL"]["success"], flush=True)

    for commit in (2, 4, 6):
        report["commit"][str(commit)] = {
            method: score(pooled, method, level, model, scale if method == "RAD" else 1.0, commit, 18, False)
            for method in ("RAD", "ELL", "NEAR", "CV")
        }
        print("COMMIT", commit, round(report["commit"][str(commit)]["RAD"]["success"], 3), flush=True)

    saved_gate = e.GATE
    for gate in (6, 8, 10):
        e.GATE = gate
        built = {}
        for offset, scene in enumerate(("zara01", "zara02", "students03")):
            built[scene] = e.collect_scenarios(np.random.default_rng(e.SEED + 1 + offset), tracks[scene], e.N_TEST)
        group = built["zara01"] + built["zara02"] + built["students03"]
        report["gate"][str(gate)] = {
            method: score(group, method, level, model, scale if method == "RAD" else 1.0)
            for method in ("RAD", "ELL", "NEAR", "CV")
        }
        print("GATE", gate, "n", len(group), round(report["gate"][str(gate)]["RAD"]["success"], 3), flush=True)
    e.GATE = saved_gate

    saved_offset = e.OFFSET
    for offset_m in (1.8, 2.2, 2.6):
        e.OFFSET = offset_m
        built = {}
        for offset, scene in enumerate(("zara01", "zara02", "students03")):
            built[scene] = e.collect_scenarios(np.random.default_rng(e.SEED + 1 + offset), tracks[scene], e.N_TEST)
        group = built["zara01"] + built["zara02"] + built["students03"]
        report["offset"][str(offset_m)] = {
            "n": len(group),
            **{
                method: score(group, method, level, model, scale if method == "RAD" else 1.0)
                for method in ("RAD", "ELL", "NEAR", "WIDE")
            },
        }
        print("OFFSET", offset_m, "n", len(group), round(report["offset"][str(offset_m)]["RAD"]["success"], 3), flush=True)
    e.OFFSET = saved_offset

    prefix_out = {"pooled": {}, "by_scene": {}}
    for method in ("RAD", "RAW", "ELL", "NEAR", "CV", "WIDE", "REACT"):
        prefix_out["pooled"][method] = score(pooled, method, level, model, scale if method == "RAD" else 1.0, 4, 18, True)
    for scene in tests:
        prefix_out["by_scene"][scene] = {
            method: score(tests[scene], method, level, model, scale if method == "RAD" else 1.0, 4, 18, True)
            for method in ("RAD", "ELL", "NEAR", "CV")
        }
    (ROOT / "results" / "prefix_test.json").write_text(json.dumps(prefix_out, indent=2), encoding="utf-8")

    out = ROOT / "results" / "extra_study.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
