# Calibrated Lead-Time Quantile Tubes for Committed Mobile-Robot Motion Through Pedestrian Crossings

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0001--2511--9118-a6ce39?logo=orcid&logoColor=white)](https://orcid.org/0009-0001-2511-9118)

Official code, generated episode lists and result logs for the manuscript **"Calibrated Lead-Time Quantile Tubes for Committed Mobile-Robot Motion Through Pedestrian Crossings"** by Hongwei Lu and Chuhan Wu.

## Overview

A mobile robot that executes a block of several cells before observing again must decide in advance how large the region reserved for a pedestrian should be at each future step. This repository implements a lead-time radial quantile tube: a radius table indexed by prediction lead, built from constant-velocity residuals on ETH at level 0.99, and scaled by a single expansion factor. The factor is selected on Hotel validation episodes under an arrival cap (17 steps) and re-solved when the commit length, the crossing geometry or the pedestrian arrival step changes. The calibrated tube is evaluated on 240 held-out UCY episodes against an expanded ellipse, an unexpanded ellipse, an unexpanded tube, fixed-radius disks and a point predictor.

| Geometry of the crossing | Avoidance trajectories on one episode |
|---|---|
| ![Geometry](figures/fig02_geometry.png) | ![Trajectories](figures/fig04_trajectory.png) |
| **Figure 2.** Lead-4 slice of the crossing: forecast, level-0.99 radial tube, expanded tube and recorded crosser at the crossing cell. | **Figure 4.** One test episode (Zara02, episode 42): the expanded tube waits and passes; the unexpanded tube collides at cell 8 at step 8. |

## Key Results

Design-point test on the 240 held-out UCY episodes (80 Zara01, 80 Zara02, 80 Students03), commit length 4 cells, level 0.99 (Table 1 of the manuscript):

| Method | Success (%) | Collision (%) | Timeout (%) | Arrival (steps) | Planning time (ms) |
|---|---:|---:|---:|---:|---:|
| **Expanded tube (α = 1.4)** | **99.2** | **0.0** | 0.8 | 16.96 | 9.20 |
| Expanded ellipse (α = 1.8) | 98.8 | 1.2 | 0.0 | 15.89 | — |
| Unexpanded tube (α = 1.0) | 94.6 | 5.4 | 0.0 | 16.11 | 6.84 |
| Ellipse (α = 1.0) | 88.8 | 11.2 | 0.0 | 15.56 | 7.24 |
| Radius 1 cell | 82.9 | 17.1 | 0.0 | 15.51 | 7.89 |
| Point predictor | 59.2 | 40.8 | 0.0 | 15.03 | 6.54 |
| Radius 3 cells | 0.4 | 0.4 | 99.2 | 17.00 | 8.20 |
| Current cell | 0.0 | 100.0 | 0.0 | — | 0.53 |

Exact McNemar tests on paired outcomes (expanded tube vs rival): expanded ellipse 2 vs 1 (p = 1); ellipse 26 vs 1 (p = 4.17 × 10⁻⁷); unexpanded tube 13 vs 2 (p = 7.39 × 10⁻³); radius 1 cell 41 vs 2 (p = 2.15 × 10⁻¹⁰); point predictor 96 vs 0 (p = 2.52 × 10⁻²⁹).

### Predictor generalization check (Table 8 and Figure 19)

The pipeline was also run with a quadratic (constant-acceleration) point forecast fitted over the last four positions, instead of the constant-velocity forecast, with the expansion factor selected afresh on Hotel validation episodes (level 0.99, commit 4):

| Point forecast | Radial tube α* → success | Expanded ellipse α* → success | Unexpanded ellipse (α = 1) |
|---|---:|---:|---:|
| Constant velocity (Table 1) | 1.4 → 99.2% | 1.8 → 98.8% | 88.8% |
| Quadratic extrapolation (Table 8) | 0.6 → 97.9% | 1.4 → 100.0% | 99.2% |

With the quadratic forecast, keeping the CV expansion 1.4 unchanged for the radial tube leads to 0.0% success (100% timeouts), whereas re-selecting on Hotel restores 97.9%. The preferred tube geometry changes with the residual structure of the point forecast.

## Data

The experiments use five public pedestrian trajectory files distributed by [OpenTraj](https://github.com/crowdbotp/OpenTraj): ETH (fit, 284 trajectories after resampling), Hotel (validation, 123), Zara01 (140), Zara02 (188) and Students03 (315).

Raw datasets are **not redistributed** in this repository. `src/run_experiment.py` downloads the five `obsmat.txt` files into `data/raw/` when they are missing:

```bash
python src/run_experiment.py   # data are fetched automatically on first run
```

Expected layout (created by the download helper):

```text
data/raw/
├── eth.txt
├── hotel.txt
├── students03.txt
├── zara01.txt
└── zara02.txt
```

Please follow the original dataset terms and cite the corresponding publications (ETH: Pellegrini et al., 2009; UCY: Lerner et al., 2007; OpenTraj: Amirian et al., 2018) when using the data.

The generated episode lists are included so the rollouts can be replayed without the raw files:

```text
episodes/
├── validation_hotel.json   # 60 Hotel validation episodes (seed 20261114)
├── test_zara01.json        # 80 Zara01 test episodes (seed 20261115)
├── test_zara02.json        # 80 Zara02 test episodes (seed 20261116)
└── test_students03.json    # 80 Students03 test episodes (seed 20261117)
```

Each JSON file stores the world-frame coordinates (in cells) of the crosser and the side-lane neighbour for every episode. `src/export_episodes.py` regenerates these files deterministically from the raw data.

## Quick Start

```bash
git clone https://github.com/3055774603-max/calibrated-quantile-tubes.git
cd calibrated-quantile-tubes
python -m venv .venv
# Windows: .venv\Scripts\activate ; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Reproduce the main test (Table 1)

```bash
python src/run_experiment.py
```

This downloads the raw data if needed, selects the expansion on Hotel, evaluates the 240 test episodes and writes `results/runs.csv` and `results/summary.json`.

### Reproduce the ablation studies

```bash
python src/study_v3.py all        # commit-aware calibration, coverage, noise, five further draws
python src/study_v3_geometry.py   # crossing-cell and side-lane-offset shifts (merges into study_v3.json)
python src/study_extra.py         # longest-clear-prefix rule, commit, gate and offset baselines
python src/study_arrival.py       # arrival-time shifts: results/arrival_study.json
```

`src/study_v3.py` also accepts individual stage names (`check`, `cac`, `coverage`, `noise`, `replicate`, `paired`). `study_v3.py` never modifies `runs.csv` or `summary.json`. In `results/study_v3.json`:
- `noise` includes the expanded ellipse (`ELLX`, α = 1.8) alongside the other methods at all four noise levels (`91.2%` success and `8.8%` collision at σ = 0.2).
- `paired_test` (also computed by `python src/study_v3.py paired`) stores the 240 per-episode `outcomes` and `arrivals` of `RAD` (α = 1.4) and its five rivals (`ELLX` at α = 1.8; `ELL`, `RAW`, `NEAR`, `CV` at α = 1.0) at commit length 4 and level 0.99, together with exact two-sided McNemar results (`only_rad`, `only_method`, `n_discordant`, `p`) computed by `exact_mcnemar()` in `src/study_v3.py` (exact binomial test on discordant pairs via `math.comb`).

### Regenerate the figures

Run the ablation scripts above (at least `study_v3.py all` or `study_v3.py noise` followed by `study_v3.py paired`) before drawing, so that `results/study_v3.json` contains the `noise` `ELLX` entries and `paired_test` outcomes read by `draw_v3.py`:

```bash
python src/draw_v3.py          # Figures 1, 2, 3, 5, 6, 8, 9, 10, 12, 13, 16, 17, 18
python src/draw_trajectory.py  # Figure 4
python src/draw_extra.py       # Figures 7, 11, 14, 15
```

`fig_paired()` computes all five McNemar statistics dynamically from `study_v3.json` (`paired_test.outcomes`) rather than using hard-coded values. Figures are drawn at 600 dpi; on systems without Microsoft Arial the scripts fall back automatically to Liberation Sans or DejaVu Sans (including mathtext) to avoid font warnings.

### Reproduce the predictor generalization study (Section 3.9)

```bash
python src/study_predictor.py    # writes results/predictor_study.json, predictor_table.csv and frozen_hotel_params.json
python src/draw_predictor.py     # writes figures/fig19_predictor.png (Figure 19) from predictor_study.json
```

`study_predictor.py` checks its CV baseline against `results/cv_reference.json` (all six configurations must match 240/240 test episodes), freezes Hotel-selected factors to `results/frozen_hotel_params.json` before evaluating UCY test episodes, and uses `exact_mcnemar()` for paired tests. `plot_style.py` holds the shared plotting style used by `draw_predictor.py`.

### Regenerate the episode lists

```bash
python src/export_episodes.py
```

## Repository Structure

```text
calibrated-quantile-tubes/
├── src/
│   ├── run_experiment.py        # quantile fit, Hotel calibration rule, rollouts, main test
│   ├── study_v3.py              # commit-aware calibration, coverage, noise, replicates, exact McNemar
│   ├── study_v3_geometry.py     # gate / side-lane offset shifts
│   ├── study_extra.py           # prefix rule, commit, gate, offset baselines
│   ├── study_arrival.py         # arrival-time shift experiments
│   ├── export_episodes.py       # deterministic export of episode lists
│   ├── study_predictor.py       # predictor generalization study (Section 3.9)
│   ├── draw_predictor.py        # predictor comparison bar chart (Figure 19)
│   ├── plot_style.py            # shared plotting style helper
│   ├── draw_v3.py               # main figures (Arial, 600 dpi, colour-blind-safe palette)
│   ├── draw_trajectory.py       # trajectory illustration (Figure 4)
│   └── draw_extra.py            # unreachable, commit shares and arrival figures
├── results/
│   ├── summary.json             # main design point, Table 1 values, forecast-unreachable counts
│   ├── runs.csv                 # one row per method / scene / episode
│   ├── study_v3.json            # commit-aware calibration, coverage, noise, replicate draws, geometry
│   ├── extra_study.json         # prefix / commit / gate / offset studies
│   ├── prefix_test.json         # longest-clear-prefix test results
│   ├── arrival_study.json       # arrival-time shifts (Table 6 and Figure 15)
│   ├── cv_reference.json        # CV design-point reference baseline for predictor_study.py
│   ├── predictor_study.json     # Section 3.9 CV vs quadratic results, per-episode outcomes and McNemar
│   ├── predictor_table.csv      # flat summary table of Section 3.9 metrics
│   └── frozen_hotel_params.json # Hotel-selected parameters frozen prior to test evaluation
├── episodes/                    # generated episode lists (validation + test)
├── figures/                     # manuscript figures (Figure 1-19 PNGs, 600 dpi)
├── data/                        # raw data directory (not tracked; see Data)
├── LICENSE                      # MIT
├── requirements.txt
└── README.md
```

## Reproducibility Notes

- All scripts use paths relative to the repository root; no local absolute paths are required.
- Seeds: Hotel validation `20261114` (60 episodes); test seeds `20261115` (Zara01), `20261116` (Zara02), `20261117` (Students03), 80 episodes each.
- Fixed parameters: 0.45 m cells, horizon 12, gate cell 8, goal cell 14, commit 4, deadline 18 steps, side-lane offset 2.2 cells, quantile level 0.99, expansion 1.4 (re-solved where stated).
- The stochastic elements are seeded (`numpy.random.default_rng`), so the episode lists and all reported numbers are deterministic.
- Code: Python 3.12; dependencies are `numpy` and `matplotlib` only. Tested with `numpy 2.4.4` and `matplotlib 3.10.9`.

## Acknowledgments

The authors thank Prof. Zhijun Guo from the School of Information Engineering, Nanchang University, for helpful comments on the manuscript.

## Citation

If this repository or the manuscript is useful in your work, please cite it using the metadata below (a journal DOI and citation entry will be added upon publication):

```bibtex
@misc{lu2026calibrated,
  author       = {Lu, Hongwei and Wu, Chuhan},
  title        = {Calibrated Lead-Time Quantile Tubes for Committed Mobile-Robot Motion Through Pedestrian Crossings},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/3055774603-max/calibrated-quantile-tubes}
}
```

Authors:
- Hongwei Lu (corresponding author), Department of Automation, School of Information Engineering, Nanchang University, Nanchang 330031, China. ORCID: [0009-0001-2511-9118](https://orcid.org/0009-0001-2511-9118). Email: 5905123081@email.ncu.edu.cn
- Chuhan Wu, School of Advanced Manufacturing, Nanchang University, Nanchang 330031, China. Email: 5904125054@email.ncu.edu.cn

Hongwei Lu and Chuhan Wu contributed equally to this work.

## License

Code and generated artefacts in this repository are released under the [MIT License](LICENSE).
