"""Export the generated episode lists used in the manuscript to episodes/*.json.

The episodes are rebuilt deterministically from the OpenTraj trajectories with the same
seeds and scenario builder as run_experiment.py.  Each file stores the world-frame
coordinates of the crosser and the side-lane neighbour (cells), so the rollout can be
replayed without the raw datasets.
"""
import json
from pathlib import Path

import numpy as np

import run_experiment as e

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "episodes"


def export(name, scene, seed, n):
    tracks = {key: e.prepare(e.load_tracks(key)) for key in e.SOURCES}
    episodes = e.collect_scenarios(np.random.default_rng(seed), tracks[scene], n)
    payload = {
        "name": name,
        "scene": scene,
        "seed": int(seed),
        "n": len(episodes),
        "cell_size_m": e.CELL_M,
        "t0": 4,
        "gate": e.GATE,
        "goal": e.GOAL,
        "commit": e.COMMIT,
        "offset": e.OFFSET,
        "episodes": [
            {
                "id": i,
                "t0": int(sc["t0"]),
                "cross": np.round(sc["cross"], 4).tolist(),
                "neighbor": np.round(sc["neighbor"], 4).tolist(),
            }
            for i, sc in enumerate(episodes)
        ],
    }
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(name, scene, "seed", seed, "episodes", len(episodes), "->", path.name, path.stat().st_size, "bytes")


def main():
    e.download()
    OUT.mkdir(parents=True, exist_ok=True)
    export("validation_hotel", "hotel", e.SEED, e.N_VAL)
    for i, scene in enumerate(("zara01", "zara02", "students03")):
        export(f"test_{scene}", scene, e.SEED + 1 + i, e.N_TEST)


if __name__ == "__main__":
    main()
