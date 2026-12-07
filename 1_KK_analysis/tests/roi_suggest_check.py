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
def marana_load_rotated_roi(
        RUN:np.ndarray|int,
        RUN_BG:np.ndarray|int|None = None,
        ANGLE_DEG:float|None = None,
        ROI:dict|None = None,
        PLOT:bool = True,
        OVER_BG_FACTOR:float = 5.0,
        PAD:int = 20,
    ):
    """THE loading function: Marana shots of RUN with the first corrections, lazy (nothing is computed yet).

        raw window the ROI needs  ->  - background (on that window)  ->  rotation  ->  ROI

    RUN:       run number (loaded with FAB) or frames over the full chip (DataArray / numpy, (train_id, dim_1, dim_2)
               or one frame).
    RUN_BG:    dark run number or dark frame (full chip) -> subtracted; None: no background subtraction.
    ANGLE_DEG: total rotation from the rotation sections above (e.g. ANGLE_FINE); None: no rotation.
    ROI:       dict(marana_dim_1=slice, marana_dim_2=slice) in the ROTATED frame (as in the plot); the raw-chip window
               it needs is calculated back, only that window is read, corrected and rotated.
               None: full chip, and the plot shows the full-chip mean with a suggested ROI to decide on, printed
               ready to paste: the box around all pixels of the mean frame (minus its median, the background
               level) above OVER_BG_FACTOR x std(dark frame)
               (rows / columns with at least 5 such pixels, against single hot pixels), + PAD px.
               Without RUN_BG the noise is estimated from the frame itself (1.4826 x MAD).
    PLOT:      mean over all shots (cached mean frame), corrected like the shots: full chip with the ROI (or the
               suggestion), profiles along both axes, and the raw-chip window that is read.

    Returns sig: (train_id, marana_dim_1, marana_dim_2) float32, coords = pixel index of the rotated full chip.
    """
    import xarray as xr
    d1, d2 = marana.DIMS

    # --- frames
    if isinstance(RUN, (int, np.integer)):
        raw = fl26tas.marana.load(daq_run=RUN)                  # lazy (dask), uint16
    else:
        raw = RUN
        if not isinstance(raw, xr.DataArray):
            raw = np.asarray(raw)
            raw = xr.DataArray(raw, dims=(('train_id',) if raw.ndim == 3 else ()) + marana.DIMS)

    # --- background
    if RUN_BG is None:
        bg = None
    elif isinstance(RUN_BG, (int, np.integer)):
        bg = marana.mean_frame(RUN_BG)                          # mean over all trains of the dark run (cached)
    else:
        bg = np.asarray(RUN_BG, dtype='float32')

    rotate = ANGLE_DEG is not None and ANGLE_DEG != 0
    roi = {d: slice(None) for d in marana.DIMS} if ROI is None else ROI

    # --- the shots: window -> - bg -> rotate -> ROI
    if rotate:
        sig = marana.rotated_roi(raw, ANGLE_DEG, roi, bg=bg)
    else:                                                       # no rotation: the window is the ROI
        sig = raw.isel(**roi).astype('float32')
        if bg is not None:
            sig = sig - np.asarray(bg, dtype='float32')[roi[d1], roi[d2]]
    sig.attrs.update(run=int(RUN) if isinstance(RUN, (int, np.integer)) else 'array',
                     bg=RUN_BG if np.isscalar(RUN_BG) else ('array' if RUN_BG is not None else 'none'),
                     angle_deg=ANGLE_DEG if rotate else 0.0,
                     roi=str({k: (v.start, v.stop) for k, v in roi.items()}))

    # --- plot: mean over all shots, corrected the same way (one frame only: fast)
    if PLOT:
        if isinstance(RUN, (int, np.integer)):
            mean = marana.mean_frame(RUN)                       # cached
        else:
            mean = raw.mean('train_id') if 'train_id' in raw.dims else raw
            mean = mean.astype('float32').compute()
        if bg is not None:
            mean = mean - np.asarray(bg, dtype='float32')
        full = marana.straighten(mean, ANGLE_DEG, mode='rotate') if rotate else mean
        p1, p2 = full.mean(d2, skipna=True), full.mean(d1, skipna=True)

        if bg is not None:                                      # noise level: same as the threshold elsewhere
            noise, src = float(np.std(bg)), 'std(dark frame)'
        else:
            v = full.values[np.isfinite(full.values)]
            noise, src = 1.4826 * float(np.median(np.abs(v - np.median(v)))), '1.4826 x MAD of the frame'
        base = float(np.nanmedian(full))                        # background level (signal is a few % of the chip);
        thr_roi = OVER_BG_FACTOR * noise                        # ~0 with dark subtraction, the offset without
        lit = (full - base > thr_roi).values                    # NaN (outside the chip) -> False

        def _span(n_on):
            on = np.where(n_on >= 5)[0]                          # >= 5 lit pixels in that row / column
            if len(on) == 0:
                return slice(0, len(n_on))
            return slice(max(int(on[0]) - PAD, 0), min(int(on[-1]) + 1 + PAD, len(n_on)))

        n1, n2 = full.sizes[d1], full.sizes[d2]
        show = {d1: _span(lit.sum(1)), d2: _span(lit.sum(0))} if ROI is None else {
            d: slice(*ROI[d].indices(n)[:2]) for d, n in [(d1, n1), (d2, n2)]}
        win = marana.raw_window(show, ANGLE_DEG, (n1, n2)) if rotate else show
        npx = lambda r: (r[d1].stop - r[d1].start) * (r[d2].stop - r[d2].start)
        if ROI is None:
            print(f'signal: mean frame - median ({base:.1f}) > {OVER_BG_FACTOR} x {src} = {thr_roi:.1f} counts '
                  f'({lit.sum()} px, {lit.mean():.1%} of the chip)')
            print(f'suggested ROI (rotated frame), paste it as ROI:\n'
                  f'    dict({d1}=slice({show[d1].start}, {show[d1].stop}), {d2}=slice({show[d2].start}, {show[d2].stop}))')
        print(f'ROI {npx(show) / (n1 * n2):.0%} of the chip, raw window read {d1} {win[d1].start}:{win[d1].stop}, '
              f'{d2} {win[d2].start}:{win[d2].stop} ({npx(win) / (n1 * n2):.0%} of the chip)')

        def _box(ax, r, **kw):
            ax.add_patch(plt.Rectangle((r[d2].start, r[d1].start), r[d2].stop - r[d2].start,
                                       r[d1].stop - r[d1].start, fill=False, **kw))

        fig = plt.figure(figsize=(16, 9))
        gs = fig.add_gridspec(2, 3, width_ratios=[3, 1, 3], height_ratios=[3, 1])
        ax_im, ax_p1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        ax_p2, ax_raw = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[0, 2])
        lo, hi = np.nanpercentile(full, [1, 99.5])
        full.plot.imshow(ax=ax_im, cmap=CMAP, vmin=lo, vmax=hi, add_colorbar=False)
        _box(ax_im, show, ec='w' if ROI is None else 'r', ls=':' if ROI is None else '--', lw=1.5,
             label='suggested ROI' if ROI is None else 'ROI')
        ax_im.set_xticks(np.arange(0, n2 + 1, 200)); ax_im.set_yticks(np.arange(0, n1 + 1, 200))
        ax_im.grid(color='w', alpha=0.25, lw=0.5); ax_im.legend(fontsize=8, loc='upper right')
        ax_im.set_title(f'rotated by {ANGLE_DEG:.3f} deg' if rotate else 'not rotated')
        if ROI is None:
            ax_im.contour(full[d2].values, full[d1].values, lit.astype(float), levels=[0.5], colors='w',
                          linewidths=0.6)                       # outline of the pixels counted as signal
        ax_p1.plot(p1.values, p1[d1].values)
        ax_p1.set(ylim=ax_im.get_ylim(), xlabel='mean counts', title=f'mean over {d2}')
        ax_p2.plot(p2[d2].values, p2.values)
        ax_p2.set(xlim=ax_im.get_xlim(), ylabel='mean counts', xlabel=d2)
        for b in (show[d1].start, show[d1].stop):
            ax_p1.axhline(b, color='r', ls='--', lw=1)
        for b in (show[d2].start, show[d2].stop):
            ax_p2.axvline(b, color='r', ls='--', lw=1)
        mean.plot.imshow(ax=ax_raw, cmap=CMAP, vmin=lo, vmax=hi, add_colorbar=False)
        _box(ax_raw, win, ec='r', ls='--', lw=1.5)
        ax_raw.set_title('raw chip (not rotated): window that is read')
        fig.suptitle(f'{sig.attrs["run"]} - bg {sig.attrs["bg"]}: mean over all shots'
                     + ('  (no ROI given: pick one)' if ROI is None else ''))
        fig.tight_layout()
        plt.show()
    return sig
plt.show = lambda: None
for fac in [5]:
    print(f'--- OVER_BG_FACTOR {fac}')
    marana_load_rotated_roi(RUN, DARK, ANGLE_DEG=79.823, ROI=None, OVER_BG_FACTOR=fac)
    plt.gcf().savefig(P + f'/db/plots/roi_fac{fac}.png', dpi=55); plt.close('all')
print('--- no bg')
_ = marana_load_rotated_roi(RUN, None, ANGLE_DEG=79.823, ROI=None, OVER_BG_FACTOR=5)
plt.gcf().savefig(P + '/db/plots/roi_nobg.png', dpi=55)
