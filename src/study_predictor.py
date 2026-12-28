"""P2 predictor generalization study.

Independent study module for Section 3.9 (predictor generalization); never modifies runs.csv or summary.json.
Protocol (fixed before test evaluation):
- ETH residual quantiles fitted over the exact fit_quantiles() window index set (5208 samples per lead).
- Main calibration rule: level fixed at 0.99 (the level selected by CV on Hotel); for RAD and ELLX
  separately, alpha* chosen on the 60 Hotel validation episodes from GRID with the exact
  study_v3.choose tie-break rule (arrival cap 17, commit 4).
- Frozen Hotel parameters are written to results/frozen_hotel_params.json (with SHA256) before
  any UCY test metric is computed; evaluate_on_test() reads only that frozen file.
- CV design-point regression gate: all 6 configs must match results/cv_reference.json 240/240.
- No wall-clock timestamps or timings are stored in JSON/CSV so independent reruns are byte-identical.

Run from package root:  python src/study_predictor.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import run_experiment as e
from study_v3 import exact_mcnemar

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
REF_PATH = ROOT / "results" / "cv_reference.json"
FROZEN_PATH = RES_DIR / "frozen_hotel_params.json"

LEVELS = (0.90, 0.95, 0.99)
GRID = (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8)
DEFAULT_LEVEL = 0.99
ARRIVAL_CAP = e.T_MAX - 1  # 17
HORIZON = e.HORIZON        # 12
COMMIT = e.COMMIT          # 4
SCENES = ("zara01", "zara02", "students03")

CONFIG_ORDER = ("RAD", "ELLX", "RAW", "ELL", "NEAR", "CV")
MCNEMAR_OPPONENTS = ("ELLX", "RAW", "ELL", "NEAR", "CV")


# ---------------------------------------------------------------------------
# Point predictors: receive ONLY a (4, 2) history window (grid units)
# ---------------------------------------------------------------------------

def predict_cv(hist, horizon=HORIZON):
    """Constant-velocity extrapolation from a (4, 2) history window (grid units)."""
    hist = np.asarray(hist, dtype=float)
    assert hist.shape == (4, 2), f"expected (4, 2) history window, got {hist.shape}"
    vel = np.diff(hist, axis=0).mean(axis=0)
    ks = np.arange(1, horizon + 1, dtype=float)
    return hist[-1][None, :] + ks[:, None] * vel[None, :]


def predict_quad(hist, horizon=HORIZON):
    """Quadratic (constant-acceleration) extrapolation from a (4, 2) history window."""
    hist = np.asarray(hist, dtype=float)
    assert hist.shape == (4, 2), f"expected (4, 2) history window, got {hist.shape}"
    s_rel = np.array([-3.0, -2.0, -1.0, 0.0])
    ks = np.arange(1, horizon + 1, dtype=float)
    out = np.empty((horizon, 2), dtype=float)
    for d in range(2):
        coef = np.polyfit(s_rel, hist[:, d], 2)
        out[:, d] = np.polyval(coef, ks)
    return out


PREDICTORS = {"cv": predict_cv, "quad": predict_quad}


# ---------------------------------------------------------------------------
# ETH residual quantiles on the exact original window set
# ---------------------------------------------------------------------------

def fit_quantiles_for(seqs, predictor):
    """Fit lon/lat/rad quantile tables on ETH for a predictor; return (model, lead_counts)."""
    predict_fn = PREDICTORS[predictor]
    buckets = {key: [[] for _ in range(HORIZON)] for key in ("lon", "lat", "rad")}
    n_windows = 0
    for seq in seqs:
        disp = np.diff(seq, axis=0)
        for t in range(3, len(seq) - HORIZON - 1):
            vel = disp[t - 3:t].mean(axis=0)
            speed = float(np.linalg.norm(vel))
            if speed < 0.15:
                continue
            fwd = vel / speed
            side = np.array([-fwd[1], fwd[0]])
            hist = np.asarray(seq[t - 3:t + 1], dtype=float)
            pred = predict_fn(hist, HORIZON)
            n_windows += 1
            for k in range(1, HORIZON + 1):
                err = seq[t + k] - pred[k - 1]
                lon = abs(float(err @ fwd))
                lat = abs(float(err @ side))
                buckets["lon"][k - 1].append(lon)
                buckets["lat"][k - 1].append(lat)
                buckets["rad"][k - 1].append(float(np.hypot(lon, lat)))
    lead_counts = {key: [len(b) for b in buckets[key]] for key in ("lon", "lat", "rad")}
    model = {"n": n_windows, "lon": {}, "lat": {}, "rad": {}}
    for level in LEVELS:
        for key in ("lon", "lat", "rad"):
            model[key][level] = np.array(
                [float(np.quantile(vals, level)) if vals else 0.5 for vals in buckets[key]],
                dtype=float,
            )
    return model, lead_counts


# ---------------------------------------------------------------------------
# Explicit-level tube geometry and rollout
# ---------------------------------------------------------------------------

def axes(kind, model, level, scale=1.0, k=1):
    """Explicit-level half-axes (a, b) in grid units."""
    kk = min(max(int(k), 1), HORIZON)
    if kind == "CV":
        return 0.55, 0.55
    if kind == "NEAR":
        return 1.0, 1.0
    if kind == "ELL":
        return (max(0.55, float(model["lon"][level][kk - 1])),
                max(0.55, float(model["lat"][level][kk - 1])))
    if kind == "ELLX":
        return (max(0.55, float(scale * model["lon"][level][kk - 1])),
                max(0.55, float(scale * model["lat"][level][kk - 1])))
    if kind in ("RAD", "RAW"):
        factor = scale if kind == "RAD" else 1.0
        r = max(0.55, float(factor * model["rad"][level][kk - 1]))
        return r, r
    raise ValueError(f"unsupported kind: {kind}")


def predicted_blocked(world, index, cell, k, kind, level, model, scale, predictor):
    if index - 3 < 0 or index + 1 >= len(world):
        return False
    hist = np.asarray(world[index - 3:index + 1], dtype=float)
    vel_cv = np.diff(hist, axis=0).mean(axis=0)
    speed = float(np.linalg.norm(vel_cv))
    fwd = np.array([1.0, 0.0]) if speed < 0.15 else vel_cv / speed
    side = np.array([-fwd[1], fwd[0]])

    # Predictor receives ONLY the 4-point history slice ending at current index.
    pred = PREDICTORS[predictor](hist, HORIZON)
    kk = min(max(int(k), 1), HORIZON)
    center = pred[kk - 1]
    a, b = axes(kind, model, level, scale, kk)

    rel = np.asarray(cell, dtype=float) - center
    return (float(rel @ fwd) / a) ** 2 + (float(rel @ side) / b) ** 2 <= 1.0


def rollout_one(sc, kind, level, model, scale=1.0, commit=COMMIT, tmax=18, predictor="cv"):
    """Returns (status, arrival), where status is 'success', 'collision' or 'timeout'."""
    obs = {"cross": sc["cross"], "neighbor": sc["neighbor"]}
    pos, t, t0 = 0, 0, sc["t0"]
    while t <= tmax:
        if pos == e.GOAL:
            return "success", float(t)
        if (pos, 0) in e.occupants(sc, t):
            return "collision", None
        step = min(commit, e.GOAL - pos)
        conflict = False
        for s in range(1, step + 1):
            cell = (pos + s, 0)
            if any(predicted_blocked(obs[key], t0 + t, cell, s, kind, level, model, scale, predictor)
                   for key in ("cross", "neighbor")):
                conflict = True
                break
        if conflict:
            t += 1
            continue
        for s in range(1, step + 1):
            pos += 1
            if (pos, 0) in e.occupants(sc, t + s):
                return "collision", None
        t += step
    if pos == e.GOAL and t <= tmax:
        return "success", float(t)
    return "timeout", None


def summarize_runs(runs):
    n = len(runs)
    n_success = sum(1 for st, _ in runs if st == "success")
    n_collision = sum(1 for st, _ in runs if st == "collision")
    n_timeout = sum(1 for st, _ in runs if st == "timeout")
    arr = [float(a) for st, a in runs if st == "success"]
    return {
        "n": n,
        "n_success": n_success,
        "n_collision": n_collision,
        "n_timeout": n_timeout,
        "success_rate": n_success / n if n else None,
        "collision_rate": n_collision / n if n else None,
        "timeout_rate": n_timeout / n if n else None,
        "mean_arrival": float(np.mean(arr)) if arr else None,
    }


def run_config(scs, kind, level, model, scale, commit, predictor, episode_keys):
    runs = [rollout_one(sc, kind, level, model, scale, commit, e.T_MAX, predictor) for sc in scs]
    status = [st for st, _ in runs]
    outcomes = [1 if st == "success" else 0 for st in status]
    arrivals = [float(a) if st == "success" else None for st, a in runs]
    return {
        "kind": kind,
        "level": level,
        "scale": scale,
        "summary": summarize_runs(runs),
        "status": status,
        "outcomes": outcomes,
        "arrivals": arrivals,
        "episode_keys": list(episode_keys),
    }


def choose_alpha(hotel, kind, model, level, predictor, commit=COMMIT, grid=GRID, cap=ARRIVAL_CAP):
    """Deterministic Hotel alpha selection equivalent to study_v3.choose (explicit level)."""
    sweep = {}
    for a in grid:
        runs = [rollout_one(sc, kind, level, model, a, commit, e.T_MAX, predictor) for sc in hotel]
        sweep[a] = summarize_runs(runs)
    best = max(v["success_rate"] for v in sweep.values())
    keep = [a for a, v in sweep.items()
            if v["success_rate"] == best and v["mean_arrival"] is not None and v["mean_arrival"] <= cap]
    if keep:
        pick = max(keep)
    else:
        tied = [a for a, v in sweep.items() if v["success_rate"] == best]
        pick = min(tied, key=lambda a: (sweep[a]["mean_arrival"] if sweep[a]["mean_arrival"] is not None else 99.0, -a))
    return pick, {str(a): v for a, v in sweep.items()}


def canonical_sha256(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def fixed_scale_map() -> dict:
    return {"RAD": 1.4, "ELLX": 1.8, "RAW": 1.0, "ELL": 1.0, "NEAR": 1.0, "CV": 1.0}


# ---------------------------------------------------------------------------
# Separated Hotel selection and UCY test evaluation
# ---------------------------------------------------------------------------

def select_on_hotel(hotel, models):
    """Run Hotel selection for both predictors and freeze parameters BEFORE test evaluation."""
    selected = {}
    sweeps = {}
    for predictor in ("cv", "quad"):
        selected[predictor] = {"level": DEFAULT_LEVEL, "scales": {}}
        sweeps[predictor] = {}
        for kind in ("RAD", "ELLX"):
            pick, sweep = choose_alpha(hotel, kind, models[predictor], DEFAULT_LEVEL, predictor)
            selected[predictor]["scales"][kind] = pick
            sweeps[predictor][kind] = sweep
            s = sweep[str(pick)]
            arr_s = f"{s['mean_arrival']:.4f}" if s["mean_arrival"] is not None else "None"
            print(
                f"[HOTEL] predictor={predictor} kind={kind}: alpha*={pick} "
                f"(Hotel success={round(100*s['success_rate'], 1)}%, mean arrival={arr_s})",
                flush=True,
            )
        for kind, fixed_scale in fixed_scale_map().items():
            if kind not in selected[predictor]["scales"]:
                selected[predictor]["scales"][kind] = fixed_scale

    payload = {
        "protocol_version": "P2-v1",
        "rule_name": "fixed_level_0.99_hotel_alpha_selection",
        "level": DEFAULT_LEVEL,
        "commit": COMMIT,
        "arrival_cap": ARRIVAL_CAP,
        "grid": list(GRID),
        "tie_break_rule": (
            "Maximize Hotel success_rate; among ties with non-null mean_arrival <= 17 choose max alpha; "
            "if no tied-maximizer has mean_arrival <= 17, among all ties of max success_rate choose min "
            "(mean_arrival if not None else 99.0, -alpha)."
        ),
        "selected": selected,
        "hotel_sweeps": sweeps,
    }
    record = {"sha256": canonical_sha256(payload), **payload}
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FROZEN_PATH.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[FREEZE] wrote {FROZEN_PATH.relative_to(ROOT)} with SHA256={record['sha256']}", flush=True)
    print("[FREEZE] Hotel parameters frozen BEFORE any UCY test metric is evaluated.", flush=True)
    return record


def read_frozen_params():
    record = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    payload = {k: v for k, v in record.items() if k != "sha256"}
    expected = canonical_sha256(payload)
    if record.get("sha256") != expected:
        raise RuntimeError("frozen_hotel_params.json SHA256 mismatch; refusing to evaluate test set")
    return record


def evaluate_on_test(pooled, episode_keys, models, predictor, frozen_record, scale_override=None):
    """Evaluate the 6 main configurations on UCY using ONLY frozen Hotel parameters.

    scale_override is used ONLY for the labelled fixed-alpha sensitivity analysis.
    """
    sel = frozen_record["selected"][predictor]
    level = sel["level"]
    scales = dict(sel["scales"]) if scale_override is None else dict(scale_override)
    out = {}
    for cfg in CONFIG_ORDER:
        kind = "CV" if cfg == "CV" else cfg
        scale = scales[cfg] if kind in ("RAD", "ELLX") else 1.0
        out[cfg] = run_config(pooled, kind, level, models[predictor], scale, COMMIT, predictor, episode_keys)
    return out


def compute_mcnemar(results_by_cfg):
    rad_out = results_by_cfg["RAD"]["outcomes"]
    mcn = {}
    for opp in MCNEMAR_OPPONENTS:
        opp_out = results_by_cfg[opp]["outcomes"]
        b01, b10, p = exact_mcnemar(rad_out, opp_out)
        mcn[opp] = {
            "only_rad": int(b01),
            "only_other": int(b10),
            "n_discordant": int(b01 + b10),
            "p": float(p),
        }
    return mcn


def fmt_p(p: float) -> str:
    if p >= 0.999999:
        return "1"
    exp = int(np.floor(np.log10(p)))
    mant = p / (10 ** exp)
    return f"{mant:.2f}e{exp:+d}"


def print_summary_block(title, results_by_cfg):
    print(f"\n=== {title} ===")
    header = f"{'Config':6s} {'kind':5s} {'scale':>5s} {'Succ%':>7s} {'Coll%':>7s} {'T.O.%':>7s} {'Arrival':>8s} {'nSucc':>6s}"
    print(header)
    for cfg in CONFIG_ORDER:
        r = results_by_cfg[cfg]
        s = r["summary"]
        print(
            f"{cfg:6s} {r['kind']:5s} {r['scale']:5.2f} "
            f"{round(100*s['success_rate'], 1):7.1f} {round(100*s['collision_rate'], 1):7.1f} "
            f"{round(100*s['timeout_rate'], 1):7.1f} "
            + (f"{s['mean_arrival']:8.2f}" if s["mean_arrival"] is not None else f"{'-':>8s}")
            + f" {s['n_success']:6d}"
        )


def main() -> None:
    t_start = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    ref = json.loads(REF_PATH.read_text(encoding="utf-8"))

    print("=== 1. Load tracks and verify track counts ===", flush=True)
    tracks = {name: e.prepare(e.load_tracks(name)) for name in e.SOURCES}
    print("track counts:", {k: len(v) for k, v in tracks.items()}, flush=True)
    assert {k: len(v) for k, v in tracks.items()} == ref["constants"]["track_counts"]

    print("\n=== 2. Fit ETH residual quantiles for CV and P2 (quad) ===", flush=True)
    models, lead_counts = {}, {}
    for predictor in ("cv", "quad"):
        m, lc = fit_quantiles_for(tracks["eth"], predictor)
        models[predictor] = m
        lead_counts[predictor] = lc["rad"]
        assert m["n"] == 5208, m["n"]
        assert all(n == 5208 for key in ("lon", "lat", "rad") for n in lc[key]), lc
        print(f"predictor={predictor}: windows n={m['n']}, samples per lead (lon/lat/rad all equal) = {lc['rad']}", flush=True)

    model_cv_orig = e.fit_quantiles(tracks["eth"])
    max_q_err = max(
        float(np.max(np.abs(models["cv"][key][lv] - model_cv_orig[key][lv])))
        for key in ("lon", "lat", "rad")
        for lv in LEVELS
    )
    assert max_q_err < 1e-12, max_q_err
    print(f"PASS: fit_quantiles_for('cv') vs e.fit_quantiles max abs diff = {max_q_err:.3e} (< 1e-12)", flush=True)
    for lv in LEVELS:
        print(
            f"  q={lv} rad quantiles (lead 1, 4, 6, 12): "
            f"CV={[round(float(models['cv']['rad'][lv][k-1]), 4) for k in (1, 4, 6, 12)]} vs "
            f"quad={[round(float(models['quad']['rad'][lv][k-1]), 4) for k in (1, 4, 6, 12)]}",
            flush=True,
        )

    print("\n=== 3. Build Hotel 60 episodes and select/freeze parameters ===", flush=True)
    hotel = e.collect_scenarios(np.random.default_rng(e.SEED), tracks["hotel"], e.N_VAL)
    assert len(hotel) == 60
    frozen_record = select_on_hotel(hotel, models)

    # Verify frozen file on disk hashes cleanly and CV Hotel picks equal baseline reference picks
    frozen_disk = read_frozen_params()
    for kind in ("RAD", "ELLX"):
        cv_pick = frozen_disk["selected"]["cv"]["scales"][kind]
        assert cv_pick == ref["hotel_cv_sweeps"][kind]["pick"], (kind, cv_pick)
        assert frozen_disk["hotel_sweeps"]["cv"][kind] == ref["hotel_cv_sweeps"][kind]["sweep"]
    print(f"PASS: CV Hotel sweeps and picks on disk match reference (RAD={ref['hotel_cv_sweeps']['RAD']['pick']}, ELLX={ref['hotel_cv_sweeps']['ELLX']['pick']})", flush=True)

    print("\n=== 4. Build UCY 240 test episodes (after Hotel freeze) ===", flush=True)
    tests = {
        scene: e.collect_scenarios(np.random.default_rng(e.SEED + 1 + i), tracks[scene], e.N_TEST)
        for i, scene in enumerate(SCENES)
    }
    pooled = tests["zara01"] + tests["zara02"] + tests["students03"]
    assert len(pooled) == 240
    episode_keys = (
        [f"zara01:{i}" for i in range(len(tests["zara01"]))]
        + [f"zara02:{i}" for i in range(len(tests["zara02"]))]
        + [f"students03:{i}" for i in range(len(tests["students03"]))]
    )

    print("\n=== 5. CV design-point regression self-test (240/240 gate) ===", flush=True)
    cv_design = {}
    design_scales = fixed_scale_map()
    for cfg in CONFIG_ORDER:
        kind = "CV" if cfg == "CV" else cfg
        cv_design[cfg] = run_config(
            pooled, kind, DEFAULT_LEVEL, models["cv"], design_scales[cfg], COMMIT, "cv", episode_keys
        )
    per_config_check = {}
    all_passed = True
    for cfg in CONFIG_ORDER:
        r = cv_design[cfg]
        rr = ref["methods"][cfg]
        status_match = sum(1 for a, b in zip(r["status"], rr["status"]) if a == b)
        out_match = sum(1 for a, b in zip(r["outcomes"], rr["outcomes"]) if a == b)
        arr_match = sum(
            1 for a, b in zip(r["arrivals"], rr["arrivals"])
            if (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-12)
        )
        max_arr_diff = max(
            (abs(a - b) for a, b in zip(r["arrivals"], rr["arrivals"]) if a is not None and b is not None),
            default=0.0,
        )
        ok = (status_match == 240 and out_match == 240 and arr_match == 240)
        all_passed = all_passed and ok
        per_config_check[cfg] = {
            "matched_status_out_of_240": status_match,
            "matched_outcomes_out_of_240": out_match,
            "matched_arrivals_out_of_240": arr_match,
            "max_arrival_abs_diff": max_arr_diff,
            "passed": bool(ok),
        }
        print(f"CV self-check {cfg:4s}: status {status_match}/240, outcomes {out_match}/240, arrivals {arr_match}/240 -> {'PASS' if ok else 'FAIL'}", flush=True)

    if not all_passed:
        raise RuntimeError("CV regression self-test failed (not all configs reached 240/240); aborting before reporting P2.")

    baseline_self_test = {
        "passed": True,
        "design_point": {"level": 0.99, "commit": COMMIT, "scales": design_scales},
        "reference_file": "results/cv_reference.json",
        "quantile_fit_check": {
            "n_windows_per_lead": 5208,
            "cv_vs_original_fit_quantiles_max_abs_diff": max_q_err,
            "tolerance": 1e-12,
            "passed": True,
        },
        "per_config": per_config_check,
    }

    print("\n=== 6. Main test evaluation reading frozen Hotel parameters from disk ===", flush=True)
    frozen_for_test = read_frozen_params()
    main_results, mcnemar = {}, {}
    for predictor in ("cv", "quad"):
        main_results[predictor] = evaluate_on_test(
            pooled, episode_keys, models, predictor, frozen_for_test
        )
        mcnemar[predictor] = compute_mcnemar(main_results[predictor])
        print_summary_block(f"Main protocol (Hotel-frozen params, predictor={predictor})", main_results[predictor])
        print(f"McNemar RAD vs rivals (predictor={predictor}):")
        for opp, m in mcnemar[predictor].items():
            print(f"  RAD vs {opp:4s}: only_rad={m['only_rad']:3d}, only_other={m['only_other']:3d}, discordant={m['n_discordant']:3d}, p={fmt_p(m['p'])}")

    # Cross-check main CV results equal design-point self-test results (since Hotel picked 1.4 / 1.8)
    for cfg in CONFIG_ORDER:
        assert main_results["cv"][cfg]["outcomes"] == cv_design[cfg]["outcomes"], cfg
        assert main_results["cv"][cfg]["status"] == ref["methods"][cfg]["status"], cfg
    print("PASS: CV main protocol results (from frozen file) also equal cv_reference design-point results on all 6 configs.", flush=True)

    print("\n=== 7. Optional sensitivity: fixed CV scales (RAD=1.4, ELLX=1.8) without Hotel re-selection ===", flush=True)
    sens = {}
    for predictor in ("quad",):  # CV fixed-scale is already identical to CV design point above
        res_s = {}
        for cfg in CONFIG_ORDER:
            kind = "CV" if cfg == "CV" else cfg
            sc_val = design_scales[cfg]
            res_s[cfg] = run_config(pooled, kind, DEFAULT_LEVEL, models[predictor], sc_val, COMMIT, predictor, episode_keys)
        sens[predictor] = {
            "note": "Fixed design-point scales (RAD=1.4, ELLX=1.8), level 0.99, without Hotel alpha re-selection; sensitivity only.",
            "scales": design_scales,
            "summary": {cfg: res_s[cfg]["summary"] for cfg in CONFIG_ORDER},
            "outcomes": {cfg: res_s[cfg]["outcomes"] for cfg in CONFIG_ORDER},
            "arrivals": {cfg: res_s[cfg]["arrivals"] for cfg in CONFIG_ORDER},
            "mcnemar_rad_vs_rivals": compute_mcnemar(res_s),
        }
        print_summary_block(f"Sensitivity (fixed alpha, predictor={predictor})", res_s)
        for opp, m in sens[predictor]["mcnemar_rad_vs_rivals"].items():
            print(f"  [fixed-alpha] RAD vs {opp:4s}: only_rad={m['only_rad']}, only_other={m['only_other']}, p={fmt_p(m['p'])}")

    # Serialize ETH quantiles with string level keys for clean JSON
    quantiles_serializable = {}
    for predictor in ("cv", "quad"):
        quantiles_serializable[predictor] = {
            "lon": {str(float(lv)): [float(x) for x in models[predictor]["lon"][lv]] for lv in LEVELS},
            "lat": {str(float(lv)): [float(x) for x in models[predictor]["lat"][lv]] for lv in LEVELS},
            "rad": {str(float(lv)): [float(x) for x in models[predictor]["rad"][lv]] for lv in LEVELS},
        }

    report = {
        "protocol_version": "P2-v1",
        "predictors": {
            "cv": "Constant-velocity extrapolation from the last 4 resampled positions (s_rel = -3, -2, -1, 0), in grid units.",
            "quad": (
                "P2: quadratic (constant-acceleration) least-squares fit per coordinate axis on s_rel = -3, -2, -1, 0 "
                "via np.polyfit(deg=2), evaluated at k = 1..12; zero fitted/tuned hyperparameters; deterministic."
            ),
            "heading_rule": "Tube orientation fwd/side uses historical CV velocity in both predictors (fwd=[1,0] if speed < 0.15).",
        },
        "constants": {
            "horizon": HORIZON, "commit": COMMIT, "t_max": e.T_MAX, "arrival_cap": ARRIVAL_CAP,
            "level_main_protocol": DEFAULT_LEVEL, "grid": list(GRID), "cell_m": e.CELL_M,
            "hotel_seed": e.SEED, "n_val": len(hotel),
            "test_seeds": [e.SEED + 1, e.SEED + 2, e.SEED + 3], "scenes": list(SCENES), "n_test": len(pooled),
        },
        "eth_quantile_fitting": {
            "window_rule": "t in range(3, len(seq) - HORIZON - 1), historical CV speed ||vel_cv|| >= 0.15, identical window set for both predictors",
            "n_windows": int(models["cv"]["n"]),
            "samples_per_lead": lead_counts,
            "cv_vs_original_max_abs_diff": max_q_err,
            "quantiles": quantiles_serializable,
        },
        "hotel_calibration": {
            "level": DEFAULT_LEVEL,
            "rule_name": frozen_record["rule_name"],
            "tie_break_rule": frozen_record["tie_break_rule"],
            "arrival_cap": ARRIVAL_CAP,
            "commit": COMMIT,
            "frozen_file": "results/frozen_hotel_params.json",
            "frozen_sha256": frozen_record["sha256"],
            "selected_level_per_predictor": {p: frozen_record["selected"][p]["level"] for p in ("cv", "quad")},
            "selected_scales": {p: frozen_record["selected"][p]["scales"] for p in ("cv", "quad")},
        },
        "baseline_self_test": baseline_self_test,
        "main_results": main_results,
        "mcnemar": mcnemar,
        "sensitivity_fixed_alpha": sens,
        "episode_keys": episode_keys,
    }

    out_json = RES_DIR / "predictor_study.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    csv_path = RES_DIR / "predictor_table.csv"
    fields = [
        "predictor", "config", "kind", "level", "scale", "n", "n_success", "n_collision", "n_timeout",
        "success_rate", "collision_rate", "timeout_rate", "mean_arrival",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for predictor in ("cv", "quad"):
            for cfg in CONFIG_ORDER:
                r = main_results[predictor][cfg]
                s = r["summary"]
                writer.writerow({
                    "predictor": predictor,
                    "config": cfg,
                    "kind": r["kind"],
                    "level": r["level"],
                    "scale": r["scale"],
                    "n": s["n"],
                    "n_success": s["n_success"],
                    "n_collision": s["n_collision"],
                    "n_timeout": s["n_timeout"],
                    "success_rate": s["success_rate"],
                    "collision_rate": s["collision_rate"],
                    "timeout_rate": s["timeout_rate"],
                    "mean_arrival": s["mean_arrival"],
                })

    print(f"\nWrote {out_json.relative_to(ROOT)} ({out_json.stat().st_size:,} bytes)")
    print(f"Wrote {csv_path.relative_to(ROOT)} ({csv_path.stat().st_size:,} bytes)")
    print(f"Total runtime: {time.perf_counter() - t_start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
