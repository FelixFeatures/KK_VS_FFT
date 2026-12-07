import matplotlib; matplotlib.use('Agg')
import time
import os, sys
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis')
sys.path.insert(0, P + '/common')
sys.path.insert(0, P + '/1_KK_analysis/packages')

import numpy as np
import matplotlib.pyplot as plt
import dask
from fab.magic import config, beamtime, fl26tas   # finds ../fab_config.yaml

import runtable
import background      # packages/background.py: which dark run belongs to a run
import marana          # packages/marana.py: mean_frame(run) = mean Marana frame over all shots

CMAP = 'nipy_spectral'
HC = 1239.84198        # eV nm
rt = runtable.load()
COLS = ['logbook_day', 'type', 'config', 'target', 'pressure_measured_mbar', 'photonE_nominal_eV', 'gmd_hall_uJ',
        'scan', 'dark_runs_auto', 'nogas_ref_runs_auto', 'description']
print('dark (closed-shutter) runs:', background.dark_runs(rt))
rt.loc[rt['type'].eq('scan'), COLS]      # all scans
RUN = 58298
DARK = None              # a run number: use this run as background. None: take it from the run table (DARK_SOURCE)
DARK_SOURCE = 'auto'     # 'auto': nearer run of dark_runs_auto (nearest dark of any day if empty)
                         # 'logbook': the closed-shutter run named in bg_runs_logbook

if DARK is None:
    DARK = background.dark_for(RUN, rt, source=DARK_SOURCE)
print(f'run {RUN}  dark {DARK}  (dark: {rt.loc[DARK, "logbook_day"]}, shutter {rt.loc[DARK, "Fast_Shutter"]}, '
      f'{rt.loc[DARK, "n_trains"]:.0f} trains)')
print(rt.loc[RUN, COLS + ['bg_runs_logbook']].to_string())
def marana_load_rotated_roi(
        RUN:np.ndarray|int,
        RUN_BG:np.ndarray|int|None=None,
        ANGLE_DEG:float = 0.0,
        ROI:dict|None = None,
        OVER_BG_FACTOR:float = 3.0,
        rt=None,
    ):
    """Marana shots of RUN: dark subtracted, rotated by ANGLE_DEG, cut to ROI (lazy, nothing is computed yet).

    Only the raw-chip window that the rotated ROI needs is cut out, dark subtracted and interpolated (bilinear,
    pivot = chip centre): the same pixels as rotating the full chip and cropping, without rotating the full chip.

    RUN:       run number (Marana loaded with FAB, dark RUN_BG subtracted), or full-chip frames that are ALREADY
               background subtracted (DataArray / numpy; RUN_BG then only gives the threshold).
    RUN_BG:    dark run number, dark frame, or None (run number: dark from the run table; array: no threshold).
    ANGLE_DEG: total rotation (e.g. ANGLE_FINE from the fine tuning); convention of marana.straighten.
    ROI:       dict(marana_dim_1=slice, marana_dim_2=slice) in the ROTATED frame (pixel index of the rotated full
               chip, as in the plots); None: full chip.

    Returns (sig, thr): sig = (train_id, marana_dim_1, marana_dim_2) float32 over the ROI, coords = rotated full-chip
    pixel index; thr = OVER_BG_FACTOR * std(dark frame) in counts (None without dark).
    """
    import xarray as xr

    is_run = isinstance(RUN, (int, np.integer))
    if is_run:
        raw = fl26tas.marana.load(daq_run=RUN)                      # lazy (dask), uint16, (train_id, dim_1, dim_2)
    else:                                                           # frames given directly, already bg subtracted
        raw = RUN
        if not isinstance(raw, xr.DataArray):
            raw = np.asarray(raw)
            raw = xr.DataArray(raw, dims=(('train_id',) if raw.ndim == 3 else ()) + marana.DIMS)

    if RUN_BG is None and is_run:                               # dark run from the run table
        if rt is None:
            rt = runtable.load()
        RUN_BG = background.dark_for(RUN, rt, source="auto")
    if RUN_BG is None:
        bg = None
    elif isinstance(RUN_BG, (int, np.integer)):
        bg = marana.mean_frame(RUN_BG)                          # over all trains (cached)
    else:
        bg = np.asarray(RUN_BG, dtype='float32')
    thr = None if bg is None else OVER_BG_FACTOR * float(np.std(bg))

    if ROI is None:
        ROI = {d: slice(None) for d in marana.DIMS}
    sig = marana.rotated_roi(raw, ANGLE_DEG, ROI, bg=bg if is_run else None)   # window -> - dark -> rotate -> ROI
    sig.attrs.update(run=RUN if is_run else 'array', bg=RUN_BG if np.isscalar(RUN_BG) else 'array', thr=thr)
    return sig, thr
bg = marana.mean_frame(DARK)
ANGLE_FINE = 79.823

# 1) identical to rotating the full chip and cropping?
raw = fl26tas.marana.load(daq_run=RUN)
R = dict(marana_dim_1=slice(1100, 1550), marana_dim_2=slice(600, 1300))
for ang in [79.823, 90, 0, -12.5]:
    a = marana_load_rotated_roi(RUN, DARK, ANGLE_DEG=ang, ROI=R, rt=rt)[0].isel(train_id=slice(0, 3)).values
    b = marana.straighten(raw.isel(train_id=slice(0, 3)).astype('float32') - bg, ang, mode='rotate').isel(**R).values
    both = ~np.isnan(a) & ~np.isnan(b)
    print(f'angle {ang}: max |roi - full_then_crop| = {np.max(np.abs(a - b)[both]):.2e}, '
          f'NaN roi/full {np.isnan(a).sum()}/{np.isnan(b).sum()}, shape {a.shape}')

_t = time.time()
ANGLE_LOAD = ANGLE_FINE       # deg, total rotation: from the fine tuning above, or a number (58298: 79.82)
ROI_LOAD = None               # dict(marana_dim_1=slice(a, b), marana_dim_2=slice(c, d)) in the ROTATED frame;
                              # None: use the suggestion below (decide from the plots, then write it here)
FRAC, PAD = 0.05, 20          # suggestion: rows / columns with mean signal > FRAC x max, plus PAD px

# fast: one frame only (the cached mean of the run), rotated over the full chip
plain0 = marana.mean_frame(RUN) - bg
full = marana.straighten(plain0, ANGLE_LOAD, mode='rotate')
d1, d2 = marana.DIMS
p1, p2 = full.mean(d2, skipna=True), full.mean(d1, skipna=True)        # profiles along both axes

def _span(p):
    v = np.nan_to_num(p.values)
    on = np.where(v > FRAC * v.max())[0]
    return slice(max(int(on[0]) - PAD, 0), min(int(on[-1]) + 1 + PAD, len(v)))

ROI_SUGGEST = {d1: _span(p1), d2: _span(p2)}
ROI_ROT = ROI_LOAD if ROI_LOAD is not None else ROI_SUGGEST
WIN = marana.raw_window(ROI_ROT, ANGLE_LOAD)
npx = lambda r: (r[d1].stop - r[d1].start) * (r[d2].stop - r[d2].start)
print(f'suggested ROI: {d1} {ROI_SUGGEST[d1].start}:{ROI_SUGGEST[d1].stop}, '
      f'{d2} {ROI_SUGGEST[d2].start}:{ROI_SUGGEST[d2].stop}')
print(f'used ROI     : {d1} {ROI_ROT[d1].start}:{ROI_ROT[d1].stop}, {d2} {ROI_ROT[d2].start}:{ROI_ROT[d2].stop}  '
      f'({npx(ROI_ROT) / 2048**2:.0%} of the chip interpolated)')
print(f'raw window   : {d1} {WIN[d1].start}:{WIN[d1].stop}, {d2} {WIN[d2].start}:{WIN[d2].stop}  '
      f'({npx(WIN) / 2048**2:.0%} of the chip cut out)')

def _box(ax, r, **kw):
    ax.add_patch(plt.Rectangle((r[d2].start, r[d1].start), r[d2].stop - r[d2].start, r[d1].stop - r[d1].start,
                               fill=False, **kw))

fig = plt.figure(figsize=(16, 9))
gs = fig.add_gridspec(2, 3, width_ratios=[3, 1, 3], height_ratios=[3, 1])
ax_im, ax_p1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
ax_p2, ax_raw = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[0, 2])
lo, hi = np.nanpercentile(full, [1, 99.5])
full.plot.imshow(ax=ax_im, cmap=CMAP, vmin=lo, vmax=hi, add_colorbar=False)
_box(ax_im, ROI_SUGGEST, ec='w', ls=':', lw=1.2, label='suggestion')
_box(ax_im, ROI_ROT, ec='r', ls='--', lw=1.5, label='ROI used')
ax_im.set_xticks(np.arange(0, 2049, 200)); ax_im.set_yticks(np.arange(0, 2049, 200))
ax_im.grid(color='w', alpha=0.25, lw=0.5); ax_im.legend(fontsize=8, loc='upper right')
ax_im.set_title(f'rotated by {ANGLE_LOAD:.3f} deg (energy along {d2})')
ax_p1.plot(p1.values, p1[d1].values); ax_p1.set(ylim=ax_im.get_ylim(), xlabel='mean counts', title=f'mean over {d2}')
ax_p2.plot(p2[d2].values, p2.values); ax_p2.set(xlim=ax_im.get_xlim(), ylabel='mean counts', xlabel=f'{d2} (energy)')
for b in (ROI_ROT[d1].start, ROI_ROT[d1].stop):
    ax_p1.axhline(b, color='r', ls='--', lw=1)
for b in (ROI_ROT[d2].start, ROI_ROT[d2].stop):
    ax_p2.axvline(b, color='r', ls='--', lw=1)
plain0.plot.imshow(ax=ax_raw, cmap=CMAP, vmin=lo, vmax=hi, add_colorbar=False)
_box(ax_raw, WIN, ec='r', ls='--', lw=1.5)
ax_raw.set_title('raw chip (not rotated): window that is read')
fig.suptitle(f'run {RUN} - dark {DARK}: plain mean, pick the ROI')
fig.tight_layout()
print(f'pick cell {time.time() - _t:.1f} s')
fig.savefig(P + '/db/plots/roi_pick_check.png', dpi=55)
_t = time.time()
sig_roi, thr_roi = marana_load_rotated_roi(RUN, DARK, ANGLE_DEG=ANGLE_LOAD, ROI=ROI_ROT, OVER_BG_FACTOR=5.0, rt=rt)
print(dict(sig_roi.sizes), sig_roi.attrs)

# check: lit-pixel average over all shots of the ROI (same reduction as before, only the ROI is rotated)
from dask.distributed import default_client, progress
lit_roi = sig_roi >= thr_roi
fut = default_client().compute([sig_roi.where(lit_roi, 0).sum('train_id', dtype='float64'),
                                lit_roi.sum('train_id', dtype='int32')])
progress(fut, notebook=False)
total_roi, count_roi = default_client().gather(fut)
avg_roi = (total_roi / count_roi.where(count_roi > 0)).astype('float32')

MIN_COUNT = 10
fig, ax = plt.subplots(1, 3, figsize=(20, 5))
for a, img, t in [(ax[0], avg_roi.where(count_roi >= MIN_COUNT), f'mean of lit shots (>= {thr_roi:.0f} counts)'),
                  (ax[1], count_roi, 'number of lit shots per pixel')]:
    lo, hi = np.nanpercentile(img, [1, 99.5])
    img.plot.imshow(ax=a, cmap=CMAP, vmin=lo, vmax=hi); a.set_title(t)
avg_roi.where(count_roi >= MIN_COUNT).mean('marana_dim_1').plot(ax=ax[2], label=f'lit mean (count >= {MIN_COUNT})')
ax[2].set(xlabel='marana_dim_2 (energy)', ylabel='counts', title='mean over marana_dim_1'); ax[2].legend()
fig.suptitle(f'run {RUN} - dark {DARK}: rotated {ANGLE_LOAD:.3f} deg, ROI, {sig_roi.sizes["train_id"]} shots')
fig.tight_layout()
print(f'\nload cell {time.time() - _t:.1f} s')
fig.savefig(P + '/db/plots/roi_load_check.png', dpi=55)
