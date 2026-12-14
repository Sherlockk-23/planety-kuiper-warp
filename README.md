# Can an inclined terrestrial ‘Planet Y’ warp the observed distant Kuiper belt?

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Open-source C99/`REBOUND` hybrid symplectic/`IAS15` $N$-body ensemble drivers, exact Gaussian elliptic-integral planetary ring solvers, converged simulation summary tables, and figure reproduction scripts accompanying:

> **Can an inclined terrestrial ‘Planet Y’ warp the observed distant Kuiper belt?**  
> Zhikai Qin and Yuxuan Li (2026)

---

## Overview

This repository provides all simulation outputs, analytical secular ring solvers, and figure scripts needed to reproduce the results and figures (`Fig. 1`–`Fig. 3` and `Table 1`) of the manuscript:

1. **Secular forcing limits on the observed low-perihelion sample (`Fig. 1`, `Table 1`)**: Exact double-averaged Gaussian ring precession rates across the 46 non-resonant distant trans-Neptunian objects (TNOs) at $80\text{--}400\,\mathrm{au}$ catalogued by Siraj, Chyba & Tremaine (2025), together with 38 multi-clone $N$-body ensembles ($16$ randomized-angle clones $= 1280$ test particles per model) evolved to $500\,\mathrm{Myr}$ with four live giant planets ($\Delta t = 0.6\,\mathrm{yr}$) and to $4.5\,\mathrm{Gyr}$ with an inner-giant quadrupole ring (`fast_j2`, $\Delta t = 3.6\,\mathrm{yr}$).
2. **Observational likelihood geometry and single-realization shot noise (`Fig. 2`)**: Sky-position-conditioned von Mises pole likelihood contours (profiling the concentration parameter $\gamma \ge 0$), leave-one-out jackknife sensitivity checks, and $1\,\mathrm{Gyr}$ single-clone $N$-body time series $s(t) = \sqrt{2\Delta\ln\mathcal{L}}$ ($1\,\mathrm{Myr}$ cadence).
3. **Secular-resonance nodal phase flip on detached orbits (`Fig. 3`)**: Exact tilted-ring forced equilibria on near-circular ($e = 0.10$) and moderately eccentric ($q = 65\,\mathrm{au}$) detached orbits versus low-perihelion ($q = 35\,\mathrm{au}$) scattering orbits, paired with $865$ live four-giant $N$-body integrations ($576$ terrestrial $M_{\rm p} \le 1\,\mathrm{M_\oplus}$ models and $288$ super-Earth controls plus $M_{\rm p} = 0$) of detached test particles over $1\,\mathrm{Gyr}$.

---

## Repository Layout

- `scripts/` — Secular ring solvers and figure reproduction:
  - `make_figures.py`: Reproduces `figures/fig1.pdf`–`figures/fig3.pdf` (and 300-DPI `.png` previews) directly from `data/`.
  - `exact_gauss_ring_solver.py`: Complete elliptic-integral $K(k), E(k)$ double-averaged giant-planet ring solver and apsidally averaged precession boost evaluation.
  - `secular_crossing_ring_forced.py`: Crossing-ring forced-inclination equilibrium solver for non-intersecting and radially crossing TNO orbits.
- `data/` — Converged $N$-body ensemble summary tables and catalogue inputs:
  - `ensemble_A_live4giant_500myr.tsv`: 38 multi-clone models on the observed low-$q$ branch evolved with four live giant planets (`50..500 Myr`, `16/16` chunks).
  - `ensemble_A_j2_4p5gyr.tsv`: 38 multi-clone models evolved to `4.5 Gyr` (`50..4500 Myr`, `16/16` chunks).
  - `ensemble_B_detached_1gyr_snapshot.tsv`: 865 live four-giant integrations of detached ($e \le 0.25$) TNOs at `1.0 Gyr` (`32/32` shards $= 2048$ particles per model).
  - `table1_46_exact_gauss_ring.tsv` & `jpl_sbdb_table1_46.json`: Exact Gaussian ring precession rates and JPL Small-Body Database orbital elements for the 46 non-resonant TNOs at $80\text{--}400\,\mathrm{au}$.
  - `giant_precession_exact_vs_quad.tsv` & `secular_swave_curves.tsv`: Precomputed exact Gaussian ring versus quadrupolar precession curves and secular-resonance validation tables.
  - `trace1clone_M0.tsv` & `trace1clone_fig3.tsv`: Direct $1\,\mathrm{Gyr}$ single-clone $N$-body $s(t)$ traces ($1\,\mathrm{Myr}$ cadence) for $M_{\rm p} = 0$ and the fiducial $0.1\,\mathrm{M_\oplus}$ model ($a_{\rm p} = 130\,\mathrm{au}, q_{\rm p} = 120\,\mathrm{au}, i_{\rm p} = 10^\circ$).
  - `sct25_exact_likelihood_audit.json`: Profiled von Mises log-likelihood summaries across the observed catalogue and multi-clone forced poles.
- `src/` & `sve/` — C99/SIMD hybrid mixed-variable symplectic + $3\,R_{\rm Hill}$ `IAS15` close-encounter ensemble drivers built on [`REBOUND`](https://github.com/hannorein/rebound) (`planety.c`, `planety_realq.c`, `planety_verdict.c`, `planety_trace1clone.c`, `py_ens.c`, `w512.c`).
- `ic/ss_rebound523.txt` — Barycentric Solar System initial conditions (Sun + 8 planets, JPL DE440/441).
- `tests/` — C99 unit and integration tests (`make test`).
- `figures/` — Output directory for `fig1.pdf`–`fig3.pdf` and `.png` previews.

---

## Quick Start

### 1. Reproduce All Manuscript Figures (`Fig. 1`–`Fig. 3`)

Requires Python $\ge 3.9$ with `numpy`, `scipy`, and `matplotlib`:

```bash
pip install numpy scipy matplotlib
python scripts/make_figures.py
```

Run the standalone Gaussian ring verification scripts:

```bash
python scripts/exact_gauss_ring_solver.py
python scripts/secular_crossing_ring_forced.py
```

### 2. Compile and Test the C99/`REBOUND` $N$-Body Suite

Requires a C99 compiler (`gcc` or `clang`) and a local build of [`REBOUND`](https://github.com/hannorein/rebound):

```bash
make REBOUND_INC=/path/to/rebound/src REBOUND_LIB="-L/path/to/rebound/src -lrebound"
make test REBOUND_INC=/path/to/rebound/src REBOUND_LIB="-L/path/to/rebound/src -lrebound"
```

Example integrations:

```bash
# Single-realization 1 Gyr shot-noise trace (1 Myr output cadence)
./build/planety_trace1clone 0.1 130.0 0.07692308 10.0 120.0 1000.0 1.0 20250814 trace_fig3.tsv ic/ss_rebound523.txt fast_j2

# Multi-clone (16 clones = 1280 test particles) live four-giant integration to 500 Myr
./build/planety_realq 0.1 130.0 0.07692308 10.0 120.0 500.0 16 20250814 realq_fig3.out ic/ss_rebound523.txt full
```

---

## License

Released under the [MIT License](LICENSE).
