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
    lo, hi = np.floor(out.min(0) + 1e-6).astype(int), np.ceil(out.max(0) - 1e-6).astype(int) + 1   # 1e-6: float rounding
    lo, hi = np.clip(lo, 0, n), np.clip(hi, 0, n)
    return dict(marana_dim_1=slice(lo[0], hi[0]), marana_dim_2=slice(lo[1], hi[1]))

bg = marana.mean_frame(DARK)
RUN, ANGLE = 58298, 90
plain_r = marana.straighten(marana.mean_frame(RUN) - bg, ANGLE, mode='rotate')
def marana_rotation_by_anlge_fine_tuning(
        IMG,
        ANGLE_DEG:float,
        X_RANGE:tuple,
        Y_RANGE:tuple|None = None,
        METHOD:str = 'max',
        BIN:int = 4,
        MIN_FRAC:float = 0.3,
        PLOT:bool = True,
        AX=None,
        CLIM:tuple|None = None,
    ):
    """Fine-tune the rotation angle from one spectral line that should be vertical (constant marana_dim_2).

    IMG:       frame ALREADY rotated by ANGLE_DEG (DataArray, energy along marana_dim_2), e.g. the rotated plain mean.
    X_RANGE:   (x_start, x_end) in marana_dim_2 that contains the line, and nothing else that is sharp.
    Y_RANGE:   (y_start, y_end) in marana_dim_1 to use; None: all rows with signal.
    METHOD:    'max' (bright line), 'min' (dip / absorption line), 'edge' (steepest rise or fall).
    BIN:       rows averaged per point (less noise).
    MIN_FRAC:  rows whose line contrast is below MIN_FRAC x the best row are skipped (gap between the half-beams).
    AX:        matplotlib axes to draw into (e.g. panels next to each other); None: own figure with colorbar.
    CLIM:      (vmin, vmax) colour scale; None: 1 / 99.5 % percentiles of the shown crop.

    For every row (bin) the line position x is found inside X_RANGE (sub-pixel: parabola through the extremum and its
    two neighbours). A straight line x = x0 + m * y is fitted (3-sigma clipped). Rotating by an extra
    d = -atan(m) makes the line vertical; rotations about the same centre add, so the total angle is ANGLE_DEG + d
    (apply it to the UNROTATED frames, in one step).

    Returns (total_angle, info): info = dict(fine_deg, slope, x0, y, x, used, rms, x_range_new, y_range_new);
    x_range_new / y_range_new: the windows around the same line in the frame rotated by total_angle;
    clim, im: colour scale and image of the plot (for a shared colorbar).
    """
    dx, dy = 'marana_dim_2', 'marana_dim_1'
    sub = IMG.sel({dx: slice(*X_RANGE)})
    if Y_RANGE is not None:
        sub = sub.sel({dy: slice(*Y_RANGE)})
    a = np.asarray(sub.transpose(dy, dx).values, dtype='float64')
    xs = sub[dx].values.astype(float)
    ys = sub[dy].values.astype(float)
    nb = len(ys) // BIN                                             # average BIN rows
    a = np.nanmean(a[:nb * BIN].reshape(nb, BIN, -1), axis=1)
    ys = ys[:nb * BIN].reshape(nb, BIN).mean(1)

    if METHOD == 'edge':
        prof = np.abs(np.gradient(a, axis=1))
    elif METHOD == 'min':
        prof = -a
    elif METHOD == 'max':
        prof = a
    else:
        raise ValueError(f"METHOD must be 'max', 'min' or 'edge', not {METHOD!r}")
    prof = np.nan_to_num(prof, nan=-np.inf)
    k = np.clip(np.argmax(prof, axis=1), 1, prof.shape[1] - 2)      # extremum per row (not on the window border)
    r = np.arange(nb)
    p0, p1, p2 = prof[r, k - 1], prof[r, k], prof[r, k + 1]
    den = p0 - 2 * p1 + p2
    sub_px = np.where(den < 0, 0.5 * (p0 - p2) / np.where(den == 0, 1, den), 0.0)   # parabola vertex, |.| <= 0.5
    x = np.interp(k + np.clip(sub_px, -0.5, 0.5), np.arange(len(xs)), xs)
    contrast = p1 - np.nanmedian(np.where(np.isfinite(prof), prof, np.nan), axis=1)   # line above its window
    used = np.isfinite(x) & np.isfinite(contrast) & (contrast >= MIN_FRAC * np.nanmax(contrast))

    for _ in range(5):                                              # straight-line fit, 3-sigma clipping
        m, x0 = np.polyfit(ys[used], x[used], 1)
        res = x - (x0 + m * ys)
        rms = np.std(res[used])
        new = used & (np.abs(res) < 3 * rms + 1e-9)
        if new.sum() == used.sum():
            break
        used = new
    fine = -np.degrees(np.arctan(m))
    total = ANGLE_DEG + fine

    # where the fitted line lands after the extra rotation by fine (about the frame centre): windows for a re-check
    c1, c2 = (IMG.sizes[dy] - 1) / 2, (IMG.sizes[dx] - 1) / 2       # coords = pixel index
    t = np.deg2rad(fine)
    yi, xi = ys[used] - c1, x0 + m * ys[used] - c2
    yo, xo = np.cos(t) * yi - np.sin(t) * xi + c1, np.sin(t) * yi + np.cos(t) * xi + c2   # output = M^T @ input
    hw = (X_RANGE[1] - X_RANGE[0]) / 2
    x_range_new = (float(np.mean(xo) - hw), float(np.mean(xo) + hw))
    y_range_new = None if Y_RANGE is None else (float(yo.min()), float(yo.max()))
    info = dict(fine_deg=fine, slope=m, x0=x0, y=ys, x=x, used=used, rms=rms,
                x_range_new=x_range_new, y_range_new=y_range_new)
    print(f'line slope dx/dy = {m:+.4f} px/px over {used.sum()} of {nb} bins, rms {rms:.2f} px  ->  '
          f'fine {fine:+.3f} deg, total angle {total:.3f} deg')

    if PLOT:
        w = X_RANGE[1] - X_RANGE[0]
        ylo, yhi = (ys[used].min(), ys[used].max()) if Y_RANGE is None else Y_RANGE
        v = IMG.sel({dx: slice(X_RANGE[0] - 1.5 * w, X_RANGE[1] + 1.5 * w),
                     dy: slice(ylo - 0.25 * (yhi - ylo), yhi + 0.25 * (yhi - ylo))})
        own = AX is None
        if own:
            fig, ax = plt.subplots(figsize=(8, 8))
        else:
            ax = AX
        lo, hi = np.nanpercentile(v.values, [1, 99.5]) if CLIM is None else CLIM
        im = v.plot.imshow(ax=ax, cmap=CMAP, vmin=lo, vmax=hi, add_colorbar=own)
        info.update(clim=(lo, hi), im=im)
        ax.add_patch(plt.Rectangle((X_RANGE[0], ylo), w, yhi - ylo, fill=False, ec='r', ls='--', lw=1.2,
                                   label='fit window'))
        ax.plot(x[used], ys[used], 'w.', ms=4, label='line position per row bin')
        ax.plot(x[~used], ys[~used], 'x', color='grey', ms=3, label='skipped')
        yy = v[dy].values[[0, -1]]
        ax.plot(x0 + m * yy, yy, 'k--', lw=1.2, label=f'fit: slope {m:+.4f}, rms {rms:.2f} px')
        ax.set_aspect('equal')                                  # true geometry: the tilt is seen as it is
        ax.legend(fontsize=8, loc='upper right')
        ax.set_title(f'rotated by {ANGLE_DEG:.3f} deg:  fine {fine:+.3f} deg  ->  total {total:.3f} deg', fontsize=10)
        if own:
            fig.tight_layout()
    return total, info
X_LINE = (880, 1020)            # marana_dim_2 window around the sharp line (in the image rotated by ANGLE)
Y_LINE = (1000, 1600)                   # e.g. (1000, 1600); None: all rows with signal

fig, axs = plt.subplots(1, 2, figsize=(15, 7), sharey=False)
ANGLE_FINE, fit = marana_rotation_by_anlge_fine_tuning(plain_r, ANGLE, X_LINE, Y_LINE, METHOD='max', AX=axs[0])

# re-rotate the raw frame with the total angle (one interpolation step) and check: the line is now vertical
plain_f = marana.straighten(marana.mean_frame(RUN) - bg, ANGLE_FINE, mode='rotate')
_ = marana_rotation_by_anlge_fine_tuning(plain_f, ANGLE_FINE, fit['x_range_new'], fit['y_range_new'],
                                         METHOD='max', AX=axs[1], CLIM=fit['clim'])   # check: fine ~ 0, same scale
fig.colorbar(fit['im'], ax=axs, label='counts', shrink=0.9)              # one colorbar for both panels
fig.suptitle(f'run {RUN}: fine tuning of the rotation (left), check after rotating by {ANGLE_FINE:.3f} deg (right)')
# for all shots: marana_rotation_by_anlge(RUN, DARK, ..., MODE='rotate', ANGLE_DEG=ANGLE_FINE)
fig.savefig(P + '/db/plots/fine_check_pair.png', dpi=55)
