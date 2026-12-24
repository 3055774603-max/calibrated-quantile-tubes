"""Hotel re-calibration of the expansion when only the pedestrian arrival step changes.

The crossing cell stays at 8 and the step at which the crosser occupies that cell is shifted.
Hotel episodes are rebuilt for every shift at the validation seed, the expansion is re-solved
at level 0.99 on the wider grid, and the frozen and the re-calibrated tubes are scored once on
the rebuilt test episodes.
Results are written to results/arrival_study.json.
"""

import json

import numpy as np

import study_v3 as s

e = s.e

SHIFTS = (-3, -2, -1, 0, 1, 2, 3)


def build_scenario(crosser, neighbor, shift):
    """Place the crosser on the crossing cell at step GATE + shift instead of GATE."""
    t0 = 4
    if len(crosser) < t0 + e.GATE + shift + 8 or len(neighbor) < t0 + e.GOAL + 8:
        return None
    cross_world = e.place_track(crosser, t0 + e.GATE + shift, np.array([float(e.GATE), 0.0]), np.array([0.0, 1.0]))
    neigh_world = e.place_track(neighbor, t0, np.array([0.0, e.OFFSET]), np.array([1.0, 0.0]))
    if cross_world is None or neigh_world is None:
        return None
    future = neigh_world[t0: t0 + e.GOAL + 6]
    if len(future) == 0 or float(np.min(np.abs(future[:, 1]))) < e.SIDE_CLEAR:
        return None
    return {"t0": t0, "cross": cross_world, "neighbor": neigh_world}


def build(tracks, scene_seed, n, shift):
    rng = np.random.default_rng(scene_seed)
    scenarios = []
    tries = 0
    while len(scenarios) < n and tries < n * 40:
        tries += 1
        crosser = tracks[int(rng.integers(0, len(tracks)))]
        neighbor = tracks[int(rng.integers(0, len(tracks)))]
        scenario = build_scenario(crosser, neighbor, shift)
        if scenario is not None:
            scenarios.append(scenario)
    return scenarios


def main():
    e.download()
    tracks = {name: e.prepare(e.load_tracks(name)) for name in e.SOURCES}
    model = e.fit_quantiles(tracks["eth"])
    out = {}
    for shift in SHIFTS:
        hotel = build(tracks["hotel"], e.SEED, e.N_VAL, shift)
        group = []
        for i, scene in enumerate(s.SCENES):
            group += build(tracks[scene], e.SEED + 1 + i, e.N_TEST, shift)
        row = {"n_hotel": len(hotel), "n_test": len(group)}
        for kind in ("RAD", "ELLX"):
            pick, sweep = s.choose(hotel, kind, model, 4)
            row[kind] = {"pick": pick, "hotel": sweep, "test": s.slim(s.score(group, kind, model, pick, 4))}
        row["RAD_frozen"] = {"test": s.slim(s.score(group, "RAD", model, 1.4, 4))}
        for kind in ("RAW", "ELL"):
            row[kind] = {"test": s.slim(s.score(group, kind, model, 1.0, 4))}
        out[str(shift)] = row
        print("shift", shift, "pick", row["RAD"]["pick"], row["ELLX"]["pick"],
              {k: round(row[k]["test"]["success"], 4) for k in ("RAD", "RAD_frozen", "ELLX", "RAW", "ELL")},
              flush=True)
    path = s.ROOT / "results" / "arrival_study.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
