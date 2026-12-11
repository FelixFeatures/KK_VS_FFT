# Working on this repo

KK investigation of the FLASH FL26 beamtime 11022169 (May 2026, He gas cell, Marana XUV spectrometer + Ocean Optics
VIS). Notebooks are edited here in VS Code and run on a remote max-jhub kernel (**flash**, FAB 1.6).

- GPFS folder: `/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation` (jhub: `mydata/beamtime11022169/shared/Felix/KK_investigation`).
- Raw data (read only): `/asap3/flash/gpfs/fl26/2026/data/11022169/raw/hdf/online-0/fl2user2/FLASH2_USER2_main_run<N>_file<k>_*.h5`.
- `fab_config.yaml` (main folder) defines the FAB channels; `from fab.magic import config, beamtime, fl26tas` searches
  upwards from the working directory. The VS Code kernel starts in `/home/fwieder`, so every notebook's setup cell
  `os.chdir`s to its GPFS folder and puts absolute `common/`, `packages/` paths on `sys.path` before importing fab.
- `common/`: `paths.py` (locations, `run_files`), `runtable.py` (`load()` -> db/run_table.csv).
- `1_KK_analysis/`: notebooks (`01_loading_and_calibration.ipynb`: run table -> FAB load -> dark subtraction -> 2D shots/
  averages -> rotation -> loading -> calibration; `02_analysis.ipynb`: PAIRS + one ROI/regions -> shots, 2D FFT, band-pass
  phase retrieval (`fpa_bp`), KKR; split from the old `01_load.ipynb`),
  `packages/` for their modules (`background.py`: `dark_for(run, rt, source='auto'|'logbook')`, `dark_runs(rt)`;
  `marana.py`: `mean_frame(run, n_trains=None)` -> mean frame over all shots, cached in
  `db/marana_mean/marana_mean_run<run>[_n<N>].npz`; the background is `mean_frame(dark)`;
  `straighten(da, angle_deg, mode='shear'|'rotate')` tilt correction, lazy, angle = tilt of an iso-energy line,
  dim_1 = const + tan(a)(dim_2 - c2); functions are cloudpickled by value because the dask workers cannot import packages/;
  `rotated_roi(frames, angle, roi, bg)` computes only the ROI of the rotated frame from the raw window it needs
  (`raw_window`), identical to rotate-full-then-crop; `REGIONS`/`check_regions`/`split_regions(da, regions)`: signal /
  between / reference rows of the rotated frame (notebook loader `marana_load_rotated_roi(..., REGIONS=)` draws them); 58298: total angle 79.82 deg, full run 17 s vs 33 s full chip), `tests/` for scripts run on jhub (`nb01_check.py` = code cells of 01 with quick params).
- `packages/energy_cal.py` = THE calibration package; notebook 01 "## Calibration" runs it (first cell = all runs,
  ROI, REGIONS signal/between/reference along dim_1, UND_RUNS, LINE_RUNS (run, 0 mbar run or None)).
  lambda = lambda0 + k (px - 1000), E = hc/lambda. `run_sums(run, setup)`: ONE pass per run -> sums of the rotated
  ROI per (undulator step, pass), row resolved, saturated + first SKIP shots out, cached db/run_sums/<run_roi_angle_
  dark...>/ (regions then free). `undulator_points` / `fit_slope` / `step_maps` (scans), `od_runs` (pooled OD =
  -ln(sumS/sumR / same of 0 mbar), map per step), `plot_lines`, `fit_line_positions` (Lorentz), `fit_joint`
  (k, lambda0, undulator offset dE together), `make_settings` + `save(NAME)` -> db/energy_cal/<NAME>.json (setup +
  calibration + inputs), `load_setup`, `describe`, `load_run(run, NAME, regions=, roi= (energy=(lo,hi) in eV), dark=,
  plot=True)`: angle fixed by the calibration, warns for another day / other dark. `to_uniform`.
  Sunday (F5, 58385-58415, dark 58412, angle 79.82): ROI dim_1 1100-1560 x dim_2 650-1350, signal 1130-1320,
  reference 1505-1540 (only the lower edge of the upper lobe, which spans ~1490-1640). Older results: 58389 k =
  -0.009445 nm/px (4.06 meV/px at 1s3p, rms 4 px, up/down +-0.6 px; 58385 +1.6 %), 1s3p 58402/58405 px 1025.16 +-
  0.55 (58401: 1026.3), undulator formula offset ~0 on Sunday; 1s4p in 58413 (no 0 mbar run) not usable.
  Saturday 58343/58342 1s3p 1025.5 +- 1.0 px, formula -34 meV; Thursday (angle 80.5, dark 58173) 5.07 meV/px.
  Old JSONs in db/energy_cal (sat_58312, cal_*, sunday_F5 before settings) cannot be loaded by load_run.
- Fringes (tests/fringe_survey.py, db/fringe_survey.csv): Thursday runs at 23.9-24.6 eV nominal show one fringe
  sideband, period ~4.5 px (raw f = (0.16, -0.155) cycles/px); most stable: 58225 (485 mbar, 23.9). 22.5 / 21.3 eV runs:
  no clear sideband. Raw max 4095 in almost all Thursday runs (saturated pixels: check before phase retrieval).
- FAB on jhub = local dask cluster on the jhub node (5 workers x 7 threads, 128 cores), not Maxwell SLURM;
  full-run Marana mean ~5-7 GB/s (58298: 103 GB in ~15 s).
- Load channels one by one (`fl26tas.marana.load(daq_run=N)`): `fl26tas.load` fails with NoDataError when any channel of
  fab_config.yaml is missing in a run (e.g. `focus_motor` in 58039). Marana is uint16 (2048x2048), cast before subtracting.
- Photon energy per train: `1239.842 / undulator_wavelength` (FAB channel added to fab_config.yaml: undulator SET
  wavelength, nm, written only on change -> ffill onto Marana trains). `opis_photon_energy` is frozen in some runs
  (21.404 eV throughout scan 58298). Marana `dim_1` is the dispersive axis (higher photon energy -> higher dim_1);
  two-beam runs show the two half-beams side by side along `dim_2`.
- Darks = `Fast_Shutter == 'Closed'` (13 runs). Most logbook `type == background` runs had the shutter OPEN (FEL on).
  Signal runs contain no FEL-off trains (weak SASE shots still carry signal), so the dark must come from a dark run.
  Dark pattern changed between Thu and Fri: 58038/58173 (min 0) differ from 58278/58313/58412 (min 70); for scan 58298
  58313 matches best (pixel corr 0.98 off-signal), residual offset +0.5 counts (tests/probe_dark_match.py).
- `db/run_table.xlsx` (+ `.csv` for jhub, no openpyxl in the flash kernel): one row per run, logbook + automatic beamtime
  table + raw files. Rebuild with `python tools/build_run_table.py` (inputs `db/_logbook_raw.pkl`, `_logbook_notes.json`,
  `damnit_beamtime.txt`, `raw_files.csv`). Columns `*_auto` are derived, not from the logbook; see its README sheet.
- Logbook: `May_Beamtime_Logbook/*.pdf` (scanned; Monday PDF is an empty printout).
- `1_KK_analysis/kk_candidate_runs.md`: runs usable for the KK test (interferometry / absorption / Kr-Ar), nominal->real
  energy, work order with dark + rotation run per data set. Rotation ~80 deg on all days (58298: 79.82); darks before
  the 16-bit HDR switch (58252/58253) differ from those after: 58241/58242 need dark 58173, not the auto 58278.

- `packages/analysis.py`: cached steps of 02_analysis (shot_image -> db/shot_frames, hann_fft2/fft_abs_mean ->
  db/fft_abs, sideband/phase_sums -> db/phase_sums, intensity_sums -> db/run_sums_ibin, pool_pairs) + the full-data
  SLURM job (the background worker / precompute.py is gone): loading cell `an.set_chunk(CHUNK)` (500) = quick look,
  a step over all shots uses the first CHUNK shots unless the all-shot result is cached; every cell
  `an.publish(section, ...)` writes its code + settings to db/analysis/state.json and `an.schedule()` submits
  `1_KK_analysis/full_job.py` (sbatch, partition upex, 1 node, 4 h, starts 60 s later; a job of older settings is
  cancelled). The job reruns the published cells in notebook order with all shots + the pool runs (logbook names the
  same 0 mbar run: 58404, 58414, 58415 for 58405), fills the caches, saves figures to db/plots/analysis/<session>/,
  result db/analysis/job_done.json (`an.status()`, `an.cancel()`, log db/analysis/job-<id>.log). Rerunning the cells
  then reads the full results; `an.pool_ready` adds the pool runs (ADD_POOL). `.lock` files: the other side waits
  instead of computing twice.

## Decisions (user)

- **08.12.2026, KK / OD of the Sunday 24.4 eV series:** OD = -ln[(S_gas/N_gas)/(S_0mbar/N_0mbar)], mean per shot only,
  0 mbar reference 58405, all shots (SKIP 5, saturated KEPT), no intensity window / masks / baseline, `NORM_REF = False`.
  Decided AGAINST: NORM_REF (adds bands in 'between'), matching shots by spectral centroid, other 0 mbar runs (none with
  the same settings; 58405 = 3 raw files, 631 shots, centroid ~25 meV below the gas runs -> drift bands +-0.3 in OD).
  Do not reintroduce these without the user. Deck slide 4 of Results/KKR_V0.pptx.

- **10.12.2026, fringe visibility (deck slide 13):** per energy column, FFT along the rows of the region (x Hann along y);
  c_0 = iFFT[F W0], c_+1 = iFFT[F W+1] e^{-2 pi i f1 y}; W0 / W+1 same-width Hann windows around 0 / the side peak,
  nothing cut along t. Measured value = coherent V = 2 |sum c_+1| / sum c_0 (sum over rows and shots of a pressure bin);
  2 sum|c_+1| / sum c_0 after averaging k shots only as a check (noise bias). Side peak VIS_F1 = 0.18 cycles/px,
  VIS_WIDTH = 0.06 (02 cell q_fft_overview). Code: `packages/visibility.py` (visibility_sums, cached db/visibility_p/);
  02 cells q_fft_mean, q_fft_overview, q_visibility (after fft2use) and q_kk_pressure (after kk_od); slides 13-17.

## State / handoff (11.12.2026, continue here)

- **Hypothesis accepted (user, 10.12.):** the extra light in 'between' at the 1s3p line is coherent light radiated by
  the target gas, phase-locked to the FEL field (not stray light / reflection): coherent fringe visibility rises
  0.045 (0 mbar) -> 0.065 (2) -> 0.08 (11) -> 0.085-0.09 (26-416 mbar), slide 17.
- **Fourier filter survey (tests/fourier_filter_survey.py, 10.12.):** filters symmetric around the sideband (any f1
  width, all t or t0 +- 60/150/300 fs) give a FLAT phase gas - 0 mbar (+-0.1-0.2 rad), no dispersive dipole phase,
  while the fringe amplitude clearly shows the line. One-sided filters (t > t0 / t < t0) give a +-KK-like dispersive
  shape, most likely imposed by the half-plane cut (analytic signal) - NOT yet shown. Proposed checks (not run):
  amplitude-only fake gas frame through H/I; known phase into the 0 mbar frame (sensitivity, sign; or notebook 03);
  |C_gas/C_vac| vs sqrt(I_gas/I_vac).
- **FFT orders (tests/fourier_orders_*.py, 11.12.):** +1 at (f1 0.18, t0 -37 fs), +2 at (0.36, ~-64 fs) with +2/+1 =
  0.41 at all pressures (fringe shape, no extra gas info), +-3 aliased near |f1| 0.45; unexplained spot (0.38, +110 fs)
  also at 0 mbar. With gas the sideband (and DC) stretch along t (the line): above noise to ~ +-200 fs around t0; the
  +1 peak is 2-3 bins in f1 and does not widen with gas.
- **Open decision - band-pass window (plot_queue #5/#6, NOT in the notebook, NOT yet run on jhub):** proposed
  FY_BAND (0.14, 0.22), SB_FILTER_T (-287, 213) fs, SB_FILTER_TAPER 'tukey0.2' (flat t0 +- 200 fs, f1 0.148-0.212;
  taper added to packages/analysis.py). Narrow t cuts (+-60 fs) remove the line; never cut at t0 (one-sided).
  Local preview: tests/fourier_filter_preview.py. User has to OK the window.
- **Next (user's plan, step by step, user checks each):** 1 filter selection figures from the notebook (fft2use +
  sb_fit via tests/queue_cell_check.py, CELLS=c01,c98e5cde,2464ab70,fft2fn,fft2show QUEUE=05_fft2use_filter.py,
  06_sb_fit_filter.py) -> 2 fpa_bp: inverse FFT, spatial + delay ramp removed (one run also with ramps kept) ->
  3 fpa_dphi: gas - 0 mbar maps and curves -> 4 compare with KK. New filter = new phase_sums cache (nothing overwritten).
- Before running on jhub: push packages/analysis.py, tests/queue_cell_check.py, plot_queue/05_*, 06_* (they are only
  in git; the server was down on 11.12.). Local scripts need `vsbridge.py pull db/fourier_survey/mean_frames_between.npz`.
- Still open from earlier: notebook 01 cell "pressure per shot" + 02 loading option (pressure binning); remind the
  user to read the pressure sorting in 01. Offers not answered: V vs k up to all shots, fringe phase arg(sum c+1) vs
  pressure, 1s2p series repeat.

## Working rules (user feedback)

- **No physics decisions without the user**: never add or change shot cuts (saturation, skip), intensity windows,
  normalisations, piston / phase corrections, masks or averaging on my own. Propose, explain the effect, let the user
  decide. Default = bare data: all shots, plain mean per shot. Every treatment is a visible switch in the notebook
  cell (default off), not hidden in a package.

- Never delete, overwrite or rename the user's existing files / progress (scripts, tests, notebooks, caches, CLAUDE.md
  sections), locally or on GPFS, unless told; new check scripts get new names; continue from the user's state.
- Every notebook cell I add or change that uses a package starts with `importlib.reload(<pkg>)`; fit functions are
  defined visibly in the notebook cell; expensive data cells are separate from cheap fit/plot cells.
- Before editing a notebook: check its mtime / the user's current cell contents; afterwards the user must do
  "File: Revert File" in VS Code (an unsaved old buffer overwrites the edit when saved).
- Plots: as uncomplicated as possible; phase maps with twilight; eV at the bottom, px on top (SHOW_PX).
- The deck Results/KKR_V0.pptx (before KKR_overview_v2.pptx) = plan / progress / thoughts logbook, via the skill
  `kk-deck` (tools/deck.ps1, COM on the open PowerPoint): keywords only, add only when asked, never write the .pptx
  on disk while it is open.
- Pressure (FAB `mbar_target`) is ~1 Hz, not per train: readout noise ~0.3 mbar, resolution 0.076 mbar, real slow
  drifts within runs, no-gas runs read -0.75..-0.9 mbar (zero offset). Earlier note: "use a smoothed p(t), not
  pressure bins"; since 08.12. the user wants binning by the measured pressure per shot over all runs (finest
  measurement = the readings, every ~11 trains; smoothing only as a switch): `packages/pressure.py`
  (`shot_pressure(run, mode='ffill'|'interp', smooth=None)`, `pressure_sums(run, setup)` one pass per run -> sums per
  0.1 mbar bin, cached db/run_sums_p/; `bin_runs(runs, setup, edges)` any grid over any runs; `mean_frames`,
  `region_spectra`). Same rules as KK: all shots after SKIP, saturated kept, no normalisation. Test:
  tests/pressure_check.py. Notebook cells (01 "pressure per shot", 02 loading option) and the plot: still to do.

## New device

- `git clone git@github.com:FelixFeatures/KK_VS_FFT.git`, then `python tools/vsbridge.py token` (jhub API token ->
  tools/.jhub/, never committed), `pip install websockets`, `python tools/vsbridge.py kernel-url` for VS Code.
- Data and all caches stay on GPFS (db/ there); the local db/plots is filled by `vsbridge.py watch`.

## Sync and test

- `python tools/vsbridge.py watch` uploads saves of `common/*.py`, notebooks, `*/packages`, `*/tests`, the run table.
- `python tools/vsbridge.py kernel-url` -> VS Code "Jupyter: Specify Jupyter server" -> pick kernel **flash**.
- Test on jhub: `python tools/vsbridge.py run 1_KK_analysis/tests/<script>.py --kernel flash --push <files>`.
- Never commit/push `tools/.jhub/` (token).

## Simulation notebook (03)

- `1_KK_analysis/03_simulation.ipynb` = the cells of 02 on simulated data; GENERATED by `python tools/build_03_simulation.py`
  (never edit 03 by hand). Parameters (`SIM`, `MATCH=dict(gas=, vac=, settings=)` on jhub) in its loading cell.
  Packages: `simulation.py` (physics, DEFAULTS, truth, match), `sim_ec.py` / `sim_an.py` (stand-ins for energy_cal /
  analysis, no disk caches). Simulated runs 9004xx = real 584xx; N_SHOTS >= 125 (02's shot cell uses shot 124).
- Keep in step with 02: skill `/sim-sync` (rebuild, `python tools/check_03_simulation.py` runs all cells locally,
  fix stand-ins, push), or `/loop 30m /sim-sync`. jhub MATCH check: `1_KK_analysis/tests/sim_match_check.py`.
  Mac: run the builder / check with `.venv/bin/python` (numpy, scipy, xarray, dask, matplotlib, websockets, ...).

## Deck (plan / progress / thoughts logbook)

- `Results/KKR_V0.pptx` (since 07.12.2026; older `KKR_overview*.pptx`): title + "Analysis setup" overview (plot cards
  rotation/ROI, calibration, calibrated load; pressure-logging note; pressure-series run table). Skill `/kk-deck`
  (`.claude/skills/kk-deck/SKILL.md`): edits go through the open PowerPoint with `tools/deck.ps1` (COM), minimal text.
  Mac (PowerPoint unlicensed, view-only): `.venv/bin/python tools/deck.py` (python-pptx on the CLOSED file, backup to
  `Results/.deck_backup/`, PNG check via Keynote), same commands.
- Rebuild from scratch (overwrites the deck): `python tools/deck_v0_crops.py` (Plots/v0_*.png from the saved outputs
  of notebook 01) then `powershell -File tools/build_deck_v0.ps1`.
