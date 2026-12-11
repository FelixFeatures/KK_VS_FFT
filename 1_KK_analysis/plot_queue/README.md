# Plot queue for the notebooks (since 10.12.2026)

Plots the user wants in a notebook, written and tested as finished cells but NOT yet inserted. They go in together, in
one batch, when the user is at the laptop (one "File: Revert File" in VS Code instead of one per plot).

Each `NN_name.py` = one cell (markdown text as `#` comments at the top, then the code), with its target position.
Test: `tests/queue_cell_check.py` runs the 02 cells CELLS on jhub, then the queued cells QUEUE
(add the file to `QUEUE` there).

| # | file | notebook | insert after cell id | status |
|---|------|----------|----------------------|--------|
| 1 | 01_kk_phase_vs_pressure.py | 02_analysis.ipynb | kk_od | tested on jhub 10.12. (db/plots/queue_check/2026-12-10_153458) |
| 2 | 02_fft_mean_all_runs.py | 02_analysis.ipynb | fft2use | decision plot (sideband / visibility), tested 10.12. (db/plots/queue_check/2026-12-10_153940); keep? |
| 3 | 03_fourier_overview.py | 02_analysis.ipynb | fft2use (after #2 if it goes in) | KEEP (user 10.12.: "where we select the side peak"); defines VIS_F1 / VIS_WIDTH; coherent + incoherent overview; tested 10.12. (db/plots/queue_check/2026-12-10_172353) |
| 4 | 04_visibility_vs_pressure.py | 02_analysis.ipynb | directly after #3 | KEEP; needs packages/visibility.py (new, cached in db/visibility_p/); incoherent k = 1..5 left, coherent right, 23.00-23.20 eV; tested 10.12. (same folder) |

**10.12.2026 18:00: #1-#4 inserted into 02_analysis.ipynb** (cell ids q_kk_pressure(_md), q_fft_mean, q_fft_overview(_md),
q_visibility(_md)); all ran from the notebook on jhub (db/plots/queue_check/2026-12-10_175933); deck slides 14-17.

| 5 | 05_fft2use_filter.py | 02_analysis.ipynb | REPLACES cell fft2use | filter proposal 11.12.: FY_BAND (0.14, 0.22), SB_FILTER_T (-287, 213) fs = t0 -37 +- 250, SB_FILTER_TAPER 'tukey0.2' (flat t0 +- 200 fs, f1 0.148-0.212; new taper in packages/analysis.py). NOT yet tested on jhub (server was down); local preview tests/fourier_filter_preview.py. Waiting for the user's OK on the window |
| 6 | 06_sb_fit_filter.py | 02_analysis.ipynb | REPLACES cell sb_fit | filter figure: dashed contour = flat part. Test together with #5: CELLS=c01,c98e5cde,2464ab70,fft2fn,fft2show QUEUE=05_fft2use_filter.py,06_sb_fit_filter.py (queue_cell_check.py now also takes 'cell:<id>' in QUEUE) |

Next steps (user, 11.12.): step by step, each checked: 1 filter selection (#5/#6) -> 2 fpa_bp (inverse FFT, spatial + delay
ramp removed; one run also with the ramps kept) -> 3 fpa_dphi (gas - 0 mbar) -> 4 compare with KK.
Background: tests/fourier_orders_maps.py (+-1, +2 orders; +2/+1 = 0.41 at all p), fourier_orders_t_strips.py (gas
stretch of the sideband along t, above noise to ~ +-200 fs), fourier_orders_f1_profile.py (+1 peak 2-3 bins in f1).
