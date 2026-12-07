import matplotlib; matplotlib.use('Agg')
import time

# ---- c01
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

# ---- c03
rt = runtable.load()
COLS = ['logbook_day', 'type', 'config', 'target', 'pressure_measured_mbar', 'photonE_nominal_eV', 'gmd_hall_uJ',
        'scan', 'dark_runs_auto', 'nogas_ref_runs_auto', 'description']
print('dark (closed-shutter) runs:', background.dark_runs(rt))
rt.loc[rt['type'].eq('scan'), COLS]      # all scans

# ---- c04
RUN = 58298
DARK = None              # a run number: use this run as background. None: take it from the run table (DARK_SOURCE)
DARK_SOURCE = 'auto'     # 'auto': nearer run of dark_runs_auto (nearest dark of any day if empty)
                         # 'logbook': the closed-shutter run named in bg_runs_logbook

if DARK is None:
    DARK = background.dark_for(RUN, rt, source=DARK_SOURCE)
print(f'run {RUN}  dark {DARK}  (dark: {rt.loc[DARK, "logbook_day"]}, shutter {rt.loc[DARK, "Fast_Shutter"]}, '
      f'{rt.loc[DARK, "n_trains"]:.0f} trains)')
print(rt.loc[RUN, COLS + ['bg_runs_logbook']].to_string())

# ---- c06
raw = fl26tas.marana.load(daq_run=RUN)          # Marana frames of RUN (lazy, uint16)
gmd = fl26tas.gmd_hall_fast.load(daq_run=RUN).isel(gmd_hall_fast_dim_1=0, gmd_hall_fast_dim_2=0)   # uJ, pulse 0
wl = fl26tas.undulator_wavelength.load(daq_run=RUN).compute()

tid = raw.train_id
g = gmd.compute().reindex(train_id=tid)                                     # GMD on the Marana trains
E = (HC / wl.reindex(train_id=tid, method='ffill')).round(2)                # photon energy (eV) per Marana train
print('Marana', dict(raw.sizes))
print(f'GMD (uJ) 5/50/95 %: {np.round(np.nanpercentile(g, [5, 50, 95]), 1)}')
print(f'photon energy {float(E.min()):.2f} .. {float(E.max()):.2f} eV, {len(np.unique(E))} values, '
      f'{int((np.diff(E.values) != 0).sum())} changes')

# ---- c09
N_DARK = None        # None: all dark trains; e.g. 200 for a quick look
bg = marana.mean_frame(DARK, n_trains=N_DARK)
print(f'dark {DARK}: {bg.attrs["n_trains"]} trains, mean {float(bg.mean()):.2f}, '
      f'min {float(bg.min()):.2f}, max {float(bg.max()):.2f}')

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
lo, hi = np.nanpercentile(bg, [1, 99.9])
bg.plot.imshow(ax=ax[0], cmap=CMAP, vmin=lo, vmax=hi)
ax[0].set_title(f'dark {DARK}: mean of {bg.attrs["n_trains"]} trains')
bg.mean('marana_dim_2').plot(ax=ax[1], label='mean over dim_2')
bg.mean('marana_dim_1').plot(ax=ax[1], label='mean over dim_1')
ax[1].set(xlabel='pixel', ylabel='counts', title='dark profiles'); ax[1].legend()
fig.tight_layout()

# ---- c11
sig = raw.astype('float32') - bg

# region shown in the plots below (pixel index slices); None: full frame
ROI = dict(marana_dim_1=slice(500, 1500), marana_dim_2=slice(400, 1100))     # 58298; 58039: (250, 950), (300, 1150)
view = sig if ROI is None else sig.isel(**ROI)
EXTENT = [int(view.marana_dim_2[0]), int(view.marana_dim_2[-1]), int(view.marana_dim_1[0]), int(view.marana_dim_1[-1])]
sig

# ---- 48c15072
def marana_rotation_by_anlge(
        RUN:np.ndarray|int, 
        RUN_BG:np.ndarray|int|None=None,
        OVER_BG_FACTOR:float = 3.0,
        rt=None,
        MODE:str|None = 'shear',
        ANGLE_DEG:float = 0.0,
        CENTER:tuple|None = None,
    ):
    """Dark-subtracted Marana shots of RUN with the spectrometer tilt corrected (lazy, nothing is computed).

    MODE='shear':  shift every column along dim_1 (energy axis only; counts conserved, dim_2 untouched)
    MODE='rotate': full rotation of the frame (bilinear; both axes)
    MODE=None:     no correction
    ANGLE_DEG: tilt of a line of constant photon energy in the raw frame, dim_1 = const + tan(ANGLE) * (dim_2 - c2);
               positive: the line rises with dim_2. After the correction such a line is one row.
    CENTER:    (dim_1, dim_2) pixel index of the pivot, default the frame centre (the shear only uses dim_2).
    Pixels whose source lies outside the frame are NaN.

    Returns (sig, thr): sig = corrected shots (train_id, dim_1, dim_2), lazy float32; thr = threshold in counts.
    """
    from dask.distributed import default_client, progress
    
    if isinstance(RUN, (int, np.integer)):
        raw = fl26tas.marana.load(daq_run=RUN)                      # lazy (dask), uint16, (train_id, dim_1, dim_2)
    else:
        raw = RUN                                                   # frames given directly (DataArray)
        if RUN_BG is None:
            raise ValueError('RUN given as frames: give RUN_BG (dark run number or frame) as well')


    if RUN_BG is None:                                          # dark run from the run table ...
        if rt is None:
            rt = runtable.load()
        RUN_BG = background.dark_for(RUN, rt, source="auto")    # ... gives a run NUMBER, loaded in the next if
    if isinstance(RUN_BG, (int, np.integer)):                   # run number (python int or numpy int)
        bg = marana.mean_frame(RUN_BG)                          # over all trains
    else:                                                       # a frame given directly (2048 x 2048)
        bg = np.asarray(RUN_BG, dtype='float32')

    thr = OVER_BG_FACTOR * float(np.std(bg))                   # ONE number, e.g. 3 x 97 = 291 counts

    sig = raw.astype('float32') - bg                            # still lazy: nothing is read yet

    # tilt correction AFTER the dark subtraction: the dark pattern belongs to the camera pixels, not to the spectrum
    sig = marana.straighten(sig, ANGLE_DEG, mode=MODE, center=CENTER)   # still lazy, per block of ~245 shots
    return sig, thr

# ---- b72f3fc2
_t=time.time()
MODE_ROT = 'rotate'       # 'shear' (small tilts only), 'rotate', None
ANGLE = 270               # deg, convention of marana.straighten; 90/180/270 are exact (pixels only move)

sig_r, thr_r = marana_rotation_by_anlge(RUN, DARK, OVER_BG_FACTOR=5.0, rt=rt, MODE=MODE_ROT, ANGLE_DEG=ANGLE)

# lit-pixel average of the corrected shots: same reduction as marana_photon_energy_scan_avg
from dask.distributed import default_client, progress
lit_r = sig_r >= thr_r
fut = default_client().compute([sig_r.where(lit_r, 0).sum('train_id', dtype='float64'),
                                lit_r.sum('train_id', dtype='int32')])
progress(fut, notebook=False)
total_r, count_r = default_client().gather(fut)
avg_r = (total_r / count_r.where(count_r > 0)).astype('float32')
plain_r = marana.straighten(marana.mean_frame(RUN) - bg, ANGLE, mode=MODE_ROT)   # plain mean, same correction

# ROI of the raw frame carried through the rotation (its bounding box in the corrected frame)
def roi_after(roi, angle, n=2048):
    if roi is None or angle == 0 or MODE_ROT is None:
        return roi
    c = (n - 1) / 2
    t = np.deg2rad(angle)
    M = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])            # input = M @ output (about centre)
    s1, s2 = roi['marana_dim_1'], roi['marana_dim_2']
    corners = np.array([[y, x] for y in (s1.start, s1.stop - 1) for x in (s2.start, s2.stop - 1)], float)
    if MODE_ROT == 'shear':
        out = corners.copy(); out[:, 0] -= (corners[:, 1] - c) * np.tan(t)     # output row = input row - shift
    else:
        out = (corners - c) @ M + c                                             # output = M^T @ input
    lo, hi = np.floor(out.min(0)).astype(int), np.ceil(out.max(0)).astype(int) + 1
    lo, hi = np.clip(lo, 0, n), np.clip(hi, 0, n)
    return dict(marana_dim_1=slice(lo[0], hi[0]), marana_dim_2=slice(lo[1], hi[1]))

ROI_R = roi_after(ROI, ANGLE)
E_DIM = 'marana_dim_2' if MODE_ROT == 'rotate' and round(ANGLE / 90) % 2 else 'marana_dim_1'   # energy axis now
X_DIM = 'marana_dim_1' if E_DIM == 'marana_dim_2' else 'marana_dim_2'                          # spatial axis now
crop = (lambda a: a) if ROI_R is None else (lambda a: a.isel(**ROI_R))
ext = crop(avg_r)
EXT_R = [int(ext.marana_dim_2[0]), int(ext.marana_dim_2[-1]), int(ext.marana_dim_1[0]), int(ext.marana_dim_1[-1])]

MIN_COUNT = 10
fig, ax = plt.subplots(1, 4, figsize=(22, 5))
for a, img, t in [(ax[0], plain_r, 'plain mean of all shots'),
                  (ax[1], avg_r.where(count_r >= MIN_COUNT), f'mean of lit shots (>= {thr_r:.0f} counts)'),
                  (ax[2], count_r, 'number of lit shots per pixel')]:
    v = crop(img).values
    lo, hi = np.nanpercentile(v, [1, 99.5])
    im = a.imshow(v, origin='lower', cmap=CMAP, vmin=lo, vmax=hi, extent=EXT_R, aspect='auto')
    fig.colorbar(im, ax=a); a.set_title(t)
    a.set(xlabel='marana_dim_2' + (' (energy)' if E_DIM == 'marana_dim_2' else ''),
          ylabel='marana_dim_1' + (' (energy)' if E_DIM == 'marana_dim_1' else ''))
ax[3].plot(crop(plain_r)[E_DIM], crop(plain_r).mean(X_DIM), label='plain mean')
ax[3].plot(crop(avg_r)[E_DIM], crop(avg_r.where(count_r >= MIN_COUNT)).mean(X_DIM),
           label=f'lit mean (count >= {MIN_COUNT})')
ax[3].set(xlabel=f'{E_DIM} (energy axis)', ylabel='counts', title=f'mean over {X_DIM}'); ax[3].legend()
fig.suptitle(f'run {RUN} - dark {DARK}: {MODE_ROT} by {ANGLE} deg, {sig_r.sizes["train_id"]} shots')
fig.tight_layout()

print(f'plot cell {time.time()-_t:.0f} s; ROI_R {ROI_R}; E_DIM {E_DIM}; NaN in avg_r region {int(np.isnan(crop(plain_r)).sum())}')
fig.savefig(P + '/db/plots/rot270_check.png', dpi=70)
# exactness: 270 deg = rot90 k=3 of the unrotated plain mean
p0 = (marana.mean_frame(RUN) - bg).values
print('equals np.rot90(k=3):', np.array_equal(plain_r.values, np.rot90(p0, 3)))
print('raw ROI sum', float(p0[500:1500, 400:1100].sum()), 'rotated ROI sum', float(crop(plain_r).sum()))
