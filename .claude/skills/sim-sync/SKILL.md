---
name: sim-sync
description: Keep 1_KK_analysis/03_simulation.ipynb in step with 02_analysis.ipynb and the packages - rebuild 03 from 02, run all its cells locally on simulated data, fix what broke in the simulation stand-ins, push to jhub. Use when the user says sync / update / check the simulation notebook, or from /loop.
---

# Sync 03_simulation with 02_analysis

03 is generated: `tools/build_03_simulation.py` copies every cell of 02 unchanged and replaces only the title,
setup and loading cells (SIM parameters on top) and appends "truth vs retrieved". Never edit 03 by hand; change
the builder or the stand-ins.

Files: `1_KK_analysis/packages/simulation.py` (physics, DEFAULTS, truth, match), `sim_ec.py` (stand-in for
energy_cal: load_setup, describe, load_run, plot_run, intensity_sums), `sim_an.py` (stand-in for analysis: no
caches / worker; shot_image, hann_fft2, sideband, phase_sums). Both stand-ins copy all names of the real package,
so new functions there work automatically unless they read runs or caches from disk.

## Steps

1. **Anything to do?** Compare modification times of `02_analysis.ipynb`, `packages/energy_cal.py`,
   `packages/analysis.py`, `packages/marana.py` with `03_simulation.ipynb`. If none is newer and the user did not
   ask explicitly: report "03 up to date" in one line and stop.
2. **Rebuild:** `python tools/build_03_simulation.py` (prints setup / loading cell indices; if it cannot find
   them, 02's setup or `SETTINGS =` cell changed: adapt the builder).
3. **Run locally:** `python tools/check_03_simulation.py` (200 shots, ~3 min; prints `cell i ok` per cell).
4. **On a failure**, find what 02 now calls that the simulation lacks:
   - a new `ec.` / `an.` function that reads runs, caches or the worker -> add a simulated version to `sim_ec.py` /
     `sim_an.py` with the same signature and return format (read the real one first);
   - a new key / coord / attr expected on the Dataset from `load_run` or `intensity_sums` -> add it in `sim_ec.py`;
   - a new loading-cell variable (run numbers, POOL, BACKGROUND, ...) -> adjust the regex rules in the builder;
   - the "truth vs retrieved" cell uses `kk`, `KK_OD_REGIONS`, `ph_res` of 02: update it in the builder if they
     were renamed.
   Never change 02, energy_cal.py or analysis.py for the simulation. Rebuild and rerun until all cells pass.
5. **Look** at the last figure of the check (truth vs retrieved, in the printed figure folder) and at one FFT
   figure: do they still make sense?
6. **Push:** `python tools/vsbridge.py push 1_KK_analysis/03_simulation.ipynb 1_KK_analysis/packages/simulation.py
   1_KK_analysis/packages/sim_ec.py 1_KK_analysis/packages/sim_an.py` (only the ones that changed). If
   `simulation.py` changed: `python tools/vsbridge.py run 1_KK_analysis/tests/sim_match_check.py --kernel flash`
   (checks MATCH on 58402 / 58405 on jhub).
7. **Report** in 2-4 lines: what changed in 02, what was adapted, all cells ok or not.
