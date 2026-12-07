import matplotlib; matplotlib.use('Agg')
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
sig = raw.astype('float32') - bg

# region shown in the plots below (pixel index slices); None: full frame
ROI = dict(marana_dim_1=slice(500, 1500), marana_dim_2=slice(400, 1100))     # 58298; 58039: (250, 950), (300, 1150)
view = sig if ROI is None else sig.isel(**ROI)
EXTENT = [int(view.marana_dim_2[0]), int(view.marana_dim_2[-1]), int(view.marana_dim_1[0]), int(view.marana_dim_1[-1])]
sig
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

    RUN: run number -> Marana loaded with FAB and the dark (RUN_BG) subtracted, or
         frames (xarray DataArray or numpy array; one frame (dim_1, dim_2) or shots (train_id, dim_1, dim_2)) that
         are ALREADY background subtracted -> no subtraction; RUN_BG is then only used for the threshold
         (RUN_BG=None: thr = None).

    MODE='shear':  shift every column along dim_1 (energy axis only; counts conserved, dim_2 untouched)
    MODE='rotate': full rotation of the frame (bilinear; both axes)
    MODE=None:     no correction
    ANGLE_DEG: tilt of a line of constant photon energy in the raw frame, dim_1 = const + tan(ANGLE) * (dim_2 - c2);
               positive: the line rises with dim_2. After the correction such a line is one row.
    CENTER:    (dim_1, dim_2) pixel index of the pivot, default the frame centre (the shear only uses dim_2).
    Pixels whose source lies outside the frame are NaN.

    Returns (sig, thr): sig = corrected shots (train_id, dim_1, dim_2) or frame, float32 (lazy if RUN is a run number
    or a lazy DataArray); thr = threshold in counts (None if RUN is an array and RUN_BG is None).
    """
    from dask.distributed import default_client, progress
    import xarray as xr
    
    is_run = isinstance(RUN, (int, np.integer))
    if is_run:
        raw = fl26tas.marana.load(daq_run=RUN)                      # lazy (dask), uint16, (train_id, dim_1, dim_2)
    else:                                                           # frames given directly, already bg subtracted
        raw = RUN
        if not isinstance(raw, xr.DataArray):                       # numpy -> DataArray (straighten needs the dims)
            raw = np.asarray(raw)
            raw = xr.DataArray(raw, dims=(('train_id',) if raw.ndim == 3 else ()) + marana.DIMS)


    if RUN_BG is None and is_run:                               # dark run from the run table ...
        if rt is None:
            rt = runtable.load()
        RUN_BG = background.dark_for(RUN, rt, source="auto")    # ... gives a run NUMBER, loaded in the next if
    if RUN_BG is None:                                          # array without dark: no threshold
        bg = None
    elif isinstance(RUN_BG, (int, np.integer)):                 # run number (python int or numpy int)
        bg = marana.mean_frame(RUN_BG)                          # over all trains
    else:                                                       # a frame given directly (2048 x 2048)
        bg = np.asarray(RUN_BG, dtype='float32')

    thr = None if bg is None else OVER_BG_FACTOR * float(np.std(bg))   # ONE number, e.g. 3 x 97 = 291 counts

    if is_run:
        sig = raw.astype('float32') - bg                        # still lazy: nothing is read yet
    else:
        sig = raw.astype('float32')                             # already background subtracted

    # tilt correction AFTER the dark subtraction: the dark pattern belongs to the camera pixels, not to the spectrum
    sig = marana.straighten(sig, ANGLE_DEG, mode=MODE, center=CENTER)   # still lazy, per block of ~245 shots
    return sig, thr

f = marana_rotation_by_anlge
s0, t0 = f(RUN, DARK, OVER_BG_FACTOR=5.0, rt=rt, MODE='rotate', ANGLE_DEG=270)       # run number (as before)
s1, t1 = f(sig, None, MODE='rotate', ANGLE_DEG=270)                                  # lazy DataArray, no bg
s2, t2 = f(sig, DARK, OVER_BG_FACTOR=5.0, MODE='rotate', ANGLE_DEG=270)              # DataArray, bg only for thr
fr = sig.isel(train_id=5).values                                                     # numpy single frame
s3, t3 = f(fr, None, MODE='shear', ANGLE_DEG=2)
s4, t4 = f(sig.isel(train_id=slice(0, 3)).values, None, MODE='rotate', ANGLE_DEG=270) # numpy shots
a0 = s0.isel(train_id=5).values
print('thr', t0, t1, t2, t3, t4)
print('run vs DataArray identical:', np.array_equal(a0, s1.isel(train_id=5).values, equal_nan=True))
print('numpy shots identical:', np.array_equal(s0.isel(train_id=2).values, s4.isel(train_id=2).values, equal_nan=True))
print('numpy frame shear dims', s3.dims, s3.shape, 'lazy s1:', s1.chunks is not None)
