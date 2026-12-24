"""Hotel re-calibration of the expansion for each crossing cell and side-lane offset.

Hotel episodes are rebuilt at the new geometry with the validation seed; the test is scored once.
Results are merged into results/study_v3.json under "geometry".
"""

import json

import numpy as np

import study_v3 as s

e = s.e


def build(tracks, scene_seed, n):
    return e.collect_scenarios(np.random.default_rng(scene_seed), tracks, n)


def main():
    e.download()
    tracks = {name: e.prepare(e.load_tracks(name)) for name in e.SOURCES}
    model = e.fit_quantiles(tracks["eth"])
    out = {"gate": {}, "offset": {}}
    for key, values, attr in (("gate", (6, 8, 10), "GATE"), ("offset", (1.8, 2.2, 2.6), "OFFSET")):
        saved = getattr(e, attr)
        for v in values:
            setattr(e, attr, v)
            hotel = build(tracks["hotel"], e.SEED, e.N_VAL)
            group = []
            for i, scene in enumerate(s.SCENES):
                group += build(tracks[scene], e.SEED + 1 + i, e.N_TEST)
            row = {}
            for kind in ("RAD", "ELLX"):
                pick, sweep = s.choose(hotel, kind, model, 4)
                row[kind] = {"pick": pick, "hotel": sweep, "test": s.slim(s.score(group, kind, model, pick, 4))}
            for kind in ("RAW", "ELL", "NEAR", "CV"):
                row[kind] = {"test": s.slim(s.score(group, kind, model, 1.0, 4))}
            out[key][str(v)] = row
            print(key, v, {k: (r.get("pick"), round(r["test"]["success"], 4)) for k, r in row.items()}, flush=True)
        setattr(e, attr, saved)
    path = s.ROOT / "results" / "study_v3.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["geometry"] = out
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("merged")


if __name__ == "__main__":
    main()
