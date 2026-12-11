"""Mean frames of 'between' (all shots, full energy width of the ROI) per run -> one file for the local filter survey
(10.12.2026). The coherent sum over shots of any linear Fourier filter = the filter applied to the FFT of the mean frame,
so the survey needs only these frames. Runs AFTER the 02 cells c01, c98e5cde, 2464ab70 in the same kernel (via
tests/queue_cell_check.py): ds_runs, region_da, SETUP_RUNS, CAL, RUNS. All shots after SKIP? -> as shot_image (mean of
all shots of the run, the same frames the notebook's FFT cells use). -> db/fourier_survey/mean_frames_between.npz
"""
import os
import numpy as np

FS_OUT = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation/db/fourier_survey'
os.makedirs(FS_OUT, exist_ok=True)
fs = {}
for r in RUNS:
    da_ = region_da(ds_runs[r], 'between')
    img, ttl = an.shot_image(r, da_, None, SETUP_RUNS)
    fs[f'{r}_img'] = np.asarray(img, 'float64')
    fs[f'{r}_mbar'] = float(np.nanmedian(ds_runs[r].mbar))
    fs[f'{r}_title'] = str(ttl)
    print(r, ttl, img.shape, flush=True)
fs['px'] = da_[da_.dims[-1]].values
fs['rows'] = da_[da_.dims[-2]].values
fs['E'] = ec.energy(CAL, fs['px'])
fs['runs'] = np.array(RUNS)
np.savez_compressed(f'{FS_OUT}/mean_frames_between.npz', **fs)
print('saved', f'{FS_OUT}/mean_frames_between.npz', flush=True)
