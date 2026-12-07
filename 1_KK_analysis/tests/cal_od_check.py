import matplotlib; matplotlib.use('Agg')
# packages/*.py (marana, background, ...) are re-imported when changed: no kernel restart
%load_ext autoreload
%autoreload 2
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
def marana_load_rotated_roi(
        RUN:np.ndarray|int,
        RUN_BG:np.ndarray|int|None = None,
        ANGLE_DEG:float|None = None,
        ROI:dict|None = None,
        PLOT:bool = True,
        OVER_BG_FACTOR:float = 5.0,
        PAD:int = 20,
        VMIN:float|None = None,
        VMAX:float|None = None,
    ):
    """THE loading function: Marana shots of RUN with the first corrections, lazy (nothing is computed yet).

        raw window the ROI needs  ->  - background (on that window)  ->  rotation  ->  ROI

    RUN:       run number (loaded with FAB) or frames over the full chip (DataArray / numpy, (train_id, dim_1, dim_2)
               or one frame).
    RUN_BG:    dark run number or dark frame (full chip) -> subtracted.
               None: dark run from the run table (closed-shutter run of the same day, background.dark_for 'auto';
               only for a run number); False: no background subtraction.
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
    VMIN, VMAX: color limits (counts) of both images; None: 1st / 99.5th percentile of the corrected mean frame.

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
    if RUN_BG is None and isinstance(RUN, (int, np.integer)):   # auto: dark run from the run table
        RUN_BG = background.dark_for(RUN, runtable.load(), source='auto')
        print(f'run {RUN}: dark run {RUN_BG} from the run table (closed-shutter run of the same day)')
    if RUN_BG is None or RUN_BG is False:
        RUN_BG = None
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
            print('no RUN_BG: the dark pattern of the camera is still in the frame and partly counts as signal, '
                  'the suggested ROI is too large -> give RUN_BG for a reliable suggestion')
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

        def _zoom(r, f=0.35):                                   # square view around a box, +- f x its size
            c1_, c2_ = (r[d1].start + r[d1].stop) / 2, (r[d2].start + r[d2].stop) / 2
            h = max(r[d1].stop - r[d1].start, r[d2].stop - r[d2].start) * (0.5 + f)
            return (c2_ - h, c2_ + h), (c1_ - h, c1_ + h)

        fig = plt.figure(figsize=(18, 9.5))
        gs = fig.add_gridspec(2, 4, width_ratios=[4, 4, 1.1, 0.12], height_ratios=[4, 1.2],
                              wspace=0.12, hspace=0.18, left=0.05, right=0.95, top=0.9, bottom=0.07)
        ax_raw, ax_im = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        ax_p1 = fig.add_subplot(gs[0, 2], sharey=ax_im)        # profile next to the rotated frame
        ax_p2 = fig.add_subplot(gs[1, 1], sharex=ax_im)        # profile under the rotated frame
        ax_cb, ax_txt = fig.add_subplot(gs[0, 3]), fig.add_subplot(gs[1, 0])
        p_lo, p_hi = np.nanpercentile(full, [1, 99.5])          # auto color scale ...
        lo = p_lo if VMIN is None else VMIN                     # ... unless given
        hi = p_hi if VMAX is None else VMAX
        if VMIN is not None or VMAX is not None:
            print(f'color scale: vmin {lo:.1f}, vmax {hi:.1f} counts (auto would be {p_lo:.1f} .. {p_hi:.1f})')
        given = ROI is not None
        roi_kw = (dict(ec='r', ls='--', lw=2, label='your ROI') if given else
                  dict(ec='w', ls=':', lw=2, label='suggested ROI'))

        # 1) raw chip: what is read
        im = mean.plot.imshow(ax=ax_raw, cmap=CMAP, vmin=lo, vmax=hi, add_colorbar=False)
        _box(ax_raw, win, ec='grey', ls='--', lw=1.2, label='raw window read (box around the ROI)')
        cc = np.array([(n1 - 1) / 2, (n2 - 1) / 2])            # ROI corners rotated back onto the raw chip
        corners = np.array([[show[d1].start, show[d2].start], [show[d1].start, show[d2].stop],
                            [show[d1].stop, show[d2].stop], [show[d1].stop, show[d2].start]], float)
        src_c = (corners - cc) @ marana._rot_matrix(ANGLE_DEG if rotate else 0).T + cc
        ax_raw.add_patch(plt.Polygon(src_c[:, ::-1], closed=True, fill=False, ec=roi_kw['ec'], ls=roi_kw['ls'],
                                     lw=2, label=roi_kw['label'] + ' (rotated back)'))
        xl, yl = _zoom(win)
        ax_raw.set(xlim=xl, ylim=yl, aspect='auto', title='1) raw chip (not rotated): only the window is read')
        ax_raw.legend(fontsize=8, loc='upper right')

        # 2) rotated frame: the ROI is set here
        full.plot.imshow(ax=ax_im, cmap=CMAP, vmin=lo, vmax=hi, add_colorbar=False)
        if not given:
            ax_im.contour(full[d2].values, full[d1].values, lit.astype(float), levels=[0.5], colors='w',
                          linewidths=0.6)                       # outline of the pixels counted as signal
        _box(ax_im, show, **roi_kw)
        xl, yl = _zoom(show)
        ax_im.set(xlim=xl, ylim=yl, aspect='auto', xlabel='')
        ax_im.set_title((f'2) rotated by {ANGLE_DEG:.3f} deg' if rotate else '2) not rotated')
                        + ':  SELECT THE ROI HERE (these coordinates)', fontweight='bold')
        ax_im.grid(color='w', alpha=0.25, lw=0.5)
        ax_im.legend(fontsize=9, loc='upper right')
        ax_p1.plot(p1.values, p1[d1].values, color='k', lw=1)
        ax_p1.set(xlabel='mean counts', ylabel='', title=f'mean over {d2}')
        ax_p1.tick_params(labelleft=False)
        ax_p2.plot(p2[d2].values, p2.values, color='k', lw=1)
        ax_p2.set(xlabel=f'{d2} (rotated)', ylabel='mean counts')
        for b in (show[d1].start, show[d1].stop):
            ax_p1.axhline(b, color=roi_kw['ec'] if given else 'grey', ls=roi_kw['ls'], lw=1.2)
        for b in (show[d2].start, show[d2].stop):
            ax_p2.axvline(b, color=roi_kw['ec'] if given else 'grey', ls=roi_kw['ls'], lw=1.2)
        fig.colorbar(im, cax=ax_cb, label='counts (mean over all shots)')

        # text: which ROI, what to paste
        roi_txt = (f'dict({d1}=slice({show[d1].start}, {show[d1].stop}), '
                   f'{d2}=slice({show[d2].start}, {show[d2].stop}))')
        if given:
            lines = ['ROI USED: yours (coordinates of panel 2)', '    ' + roi_txt]
        else:
            lines = ['NO ROI GIVEN: suggestion shown (white). Select the ROI in panel 2, paste it as ROI:',
                     '    ' + roi_txt,
                     f'suggestion = box around pixels with mean - median > {OVER_BG_FACTOR} x {src}',
                     f'             = {thr_roi:.1f} counts (white outline), + {PAD} px']
        lines += [f'raw window read: {d1} {win[d1].start}:{win[d1].stop}, {d2} {win[d2].start}:{win[d2].stop}'
                  f'  ({npx(win) / (n1 * n2):.0%} of the chip; ROI {npx(show) / (n1 * n2):.0%})']
        ax_txt.axis('off')
        ax_txt.text(0, 0.95, '\n'.join(lines), va='top', ha='left', family='monospace', fontsize=9,
                    transform=ax_txt.transAxes, color='r' if given else 'k')
        fig.suptitle(f'run {sig.attrs["run"]} - bg {sig.attrs["bg"]}: mean over all shots', fontsize=13)
        plt.show()
    return sig
plt.show = lambda: None
sig_roi = marana_load_rotated_roi(58312, 58313, ANGLE_DEG=79.82259560161329, ROI=dict(marana_dim_1=slice(1050, 1569), marana_dim_2=slice(120, 1349)), PLOT=False)
def scan_spectra(sig, RUN=None, ROW_STAT='median', SKIP=5, E_ROUND=2):
    """Mean spectrum per photon-energy step of a scan.

    sig:      (train_id, marana_dim_1, marana_dim_2) from marana_load_rotated_roi (rotated: marana_dim_2 = energy).
    RUN:      for the undulator wavelength; None: sig.attrs['run'].
    ROW_STAT: 'median' or 'mean' over the rows (marana_dim_1) -> one spectrum per shot.
    SKIP:     shots dropped after each change of the photon energy (undulator still moving).
    E_ROUND:  photon energy rounded to this many decimals (eV) to define the steps.

    Returns spec (E_nominal, marana_dim_2): mean spectrum per step; coords E_real (logbook fit
    nominal = 1.0445 real + 0.2482) and n_shots; attrs: prof = per-shot spectra (train_id, marana_dim_2), E per shot.
    """
    import pandas as pd
    import xarray as xr
    d1, d2 = sig.dims[-2:]
    RUN = sig.attrs.get('run') if RUN is None else RUN

    # 1) one spectrum per shot (reads all shots of the ROI)
    prof = sig.median(d1) if ROW_STAT == 'median' else sig.mean(d1)
    try:
        from dask.distributed import default_client, progress
        client = default_client()
    except (ImportError, ValueError):
        client = None
    if client is None:
        prof = prof.compute()
    else:
        print(f'run {RUN}: {ROW_STAT} over {sig.sizes[d1]} rows of {sig.sizes["train_id"]} shots')
        fut = client.compute(prof); progress(fut); prof = fut.result()

    # 2) photon energy per shot: undulator SET wavelength, written only on change -> ffill onto the Marana trains
    wl = fl26tas.undulator_wavelength.load(daq_run=RUN).compute()
    w = pd.Series(np.asarray(wl.values, float), index=wl.train_id.values).sort_index()
    w = w[~w.index.duplicated(keep='last')]
    tid = prof.train_id.values
    E = (HC / w.reindex(tid, method='ffill').bfill()).round(E_ROUND).values

    change = np.r_[True, E[1:] != E[:-1]]                        # first shot of each step
    first = np.where(change)[0]
    pos = np.arange(len(E)) - first[np.cumsum(change) - 1]       # shot number within its step
    keep = (pos >= SKIP) & np.isfinite(E)

    # 3) mean per step (a step visited twice, e.g. interrupted scan, is merged)
    p = prof.values
    steps = np.unique(E[keep])
    spec = np.stack([np.nanmean(p[keep & (E == e)], axis=0) for e in steps]).astype('float32')
    n = np.array([(keep & (E == e)).sum() for e in steps])
    print(f'{len(steps)} steps {steps[0]:.2f} .. {steps[-1]:.2f} eV nominal, shots per step {n.min()} .. {n.max()} '
          f'({(~keep).sum()} shots skipped after energy changes)')
    return xr.DataArray(spec, dims=('E_nominal', d2),
                        coords={'E_nominal': steps, d2: prof[d2].values, 'n_shots': ('E_nominal', n),
                                'E_real': ('E_nominal', (steps - 0.2482) / 1.0445)},
                        attrs={'run': RUN, 'row_stat': ROW_STAT, 'prof': prof, 'E_shot': E})


def pseudo_od(spec, METHOD='savgol', WIDTH_PX=15, N_ITER=5, MIN_FRAC=0.2):
    """Pseudo OD -ln(S / S_smooth) per step and its mean over all steps (see markdown above).

    spec:     (E_nominal, marana_dim_2) from scan_spectra.
    METHOD:   'savgol' (Savitzky-Golay on ln S, window 4 x WIDTH_PX + 1), 'gauss' (Gaussian smoothing,
              sigma WIDTH_PX) or 'fourier' (hard low pass at 1 / (2 pi WIDTH_PX)).
    N_ITER:   smoothing passes; after each the dips are lifted onto the smooth curve.
    MIN_FRAC: OD only where S_smooth > MIN_FRAC x max of that step (lit part of the spectrum).

    Returns dict: od, smooth (E_nominal, marana_dim_2); od_mean, weight (marana_dim_2) = weighted mean over the steps
    and the summed weight (photons) behind it.
    """
    from scipy import ndimage
    S = np.nan_to_num(spec.values.astype('float64'))
    pad = int(4 * WIDTH_PX)

    def smooth(a):
        if METHOD == 'savgol':                                       # polynomial (order 3) fit in ln S, window
            from scipy.signal import savgol_filter                   # 4 x WIDTH_PX + 1: keeps a Gaussian envelope
            floor = 1e-3 * a.max(axis=1, keepdims=True) + 1e-9      # (= parabola in ln S) exactly
            return np.exp(savgol_filter(np.log(np.maximum(a, floor)), 4 * int(WIDTH_PX) + 1, 3, axis=-1,
                                        mode='interp'))
        if METHOD == 'gauss':
            return ndimage.gaussian_filter1d(a, WIDTH_PX, axis=-1, mode='nearest')
        if METHOD == 'fourier':
            ap = np.pad(a, ((0, 0), (pad, pad)), mode='reflect')     # against wrap-around at the ROI edges
            F = np.fft.rfft(ap, axis=-1)
            F[:, np.fft.rfftfreq(ap.shape[-1]) > 1 / (2 * np.pi * WIDTH_PX)] = 0
            return np.fft.irfft(F, n=ap.shape[-1], axis=-1)[:, pad:-pad]
        raise ValueError(f"METHOD must be 'savgol', 'gauss' or 'fourier', not {METHOD!r}")

    work = S.copy()
    for _ in range(N_ITER):
        sm = smooth(work)
        work = np.maximum(S, sm)                                     # dips lifted: lines don't pull sm down
    lit = sm > MIN_FRAC * sm.max(axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        od = np.where(lit & (S > 0), -np.log(S / sm), np.nan)
    w = np.where(np.isfinite(od), sm, 0)
    weight = w.sum(0)
    with np.errstate(invalid='ignore'):
        od_mean = np.nansum(np.nan_to_num(od) * w, 0) / weight       # NaN where no step is lit

    d2 = spec.dims[-1]
    cxy = {k: v for k, v in spec.coords.items()}
    mk = lambda a: spec.copy(data=a.astype('float32'))
    attrs = dict(method=METHOD, width_px=WIDTH_PX, n_iter=N_ITER, min_frac=MIN_FRAC, run=spec.attrs.get('run'))
    od_da, sm_da = mk(od), mk(sm)
    od_da.attrs, sm_da.attrs = attrs, attrs
    import xarray as xr
    return dict(od=od_da, smooth=sm_da,
                od_mean=xr.DataArray(od_mean.astype('float32'), dims=(d2,), coords={d2: spec[d2].values}, attrs=attrs),
                weight=xr.DataArray(weight.astype('float32'), dims=(d2,), coords={d2: spec[d2].values}))
def show_pseudo_od(spec, res, STEPS=None, PROM=0.02, OD_CLIM=None):
    """Plots of the pseudo OD; returns the lines found in the mean OD (pixel, OD, prominence, width in px).

    STEPS:   nominal energies (eV) of the steps shown with S and S_smooth; None: 4 spread over the scan.
    PROM:    minimal prominence of a line in the mean OD (scipy find_peaks).
    OD_CLIM: color limit of the OD map (+-); None: 99th percentile of |OD|.
    """
    from scipy.signal import find_peaks
    import pandas as pd
    d2 = spec.dims[-1]
    px = spec[d2].values
    E = spec.E_nominal.values
    od, sm, odm = res['od'], res['smooth'], res['od_mean']
    a = res['od'].attrs

    fig = plt.figure(figsize=(18, 11), layout='constrained')
    gs = fig.add_gridspec(3, 2, height_ratios=[3, 2, 2])
    ax_s, ax_o = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1], sharex=None)
    ax_st, ax_m = fig.add_subplot(gs[1, :]), fig.add_subplot(gs[2, :])
    ax_o.sharex(ax_s); ax_st.sharex(ax_s); ax_m.sharex(ax_s)

    # 1) spectra per step, normalised to their max: SASE moves diagonally, lines stay vertical
    norm = spec / spec.max(d2)
    im = ax_s.pcolormesh(px, E, norm.values, cmap=CMAP, vmin=0, vmax=1, shading='nearest')
    fig.colorbar(im, ax=ax_s, label='S / max (per step)')
    ax_s.set(ylabel='photon energy nominal (eV)', title=f'1) spectrum per step ({spec.attrs.get("row_stat")} over rows)')

    # 2) pseudo OD per step
    c = float(np.nanpercentile(np.abs(od.values), 99)) if OD_CLIM is None else OD_CLIM
    im = ax_o.pcolormesh(px, E, od.values, cmap='RdBu_r', vmin=-c, vmax=c, shading='nearest')
    fig.colorbar(im, ax=ax_o, label='-ln(S / S_smooth)')
    ax_o.set(ylabel='photon energy nominal (eV)',
             title=f'2) pseudo OD per step ({a["method"]}, width {a["width_px"]} px, {a["n_iter"]} passes)')

    # 3) a few steps: is S_smooth the envelope without the lines?
    if STEPS is None:
        STEPS = E[np.linspace(0, len(E) - 1, 6).astype(int)[1:-1]]
    for i, e in enumerate(STEPS):
        k = int(np.argmin(np.abs(E - e)))
        l, = ax_st.plot(px, spec.values[k], lw=0.8, label=f'{E[k]:.2f} eV ({int(spec.n_shots[k])} shots)')
        ax_st.plot(px, sm.values[k], lw=1.5, ls='--', color=l.get_color())
    ax_st.set(ylabel='counts', title='3) single steps: S (solid) and S_smooth (dashed)')
    ax_st.legend(fontsize=8, ncol=len(STEPS))

    # 4) mean pseudo OD over all steps + lines found
    v = np.nan_to_num(odm.values)
    pk, prop = find_peaks(v, prominence=PROM, width=1)
    ax_m.plot(px, odm.values, color='k', lw=1)
    ax_m.plot(px[pk], v[pk], 'rv')
    for p_ in pk:
        ax_m.annotate(f'{px[p_]}', (px[p_], v[p_]), textcoords='offset points', xytext=(0, 6), ha='center',
                      fontsize=8, color='r')
    ax_m.axhline(0, color='grey', lw=0.5)
    ax_m.set(xlabel=f'{d2} (rotated, energy axis)', ylabel='mean pseudo OD',
             title=f'4) mean over all steps, weighted with S_smooth: {len(pk)} lines with prominence >= {PROM}')
    fig.suptitle(f'run {spec.attrs.get("run")}: pseudo OD of the scan')
    plt.show()

    lines = pd.DataFrame({'pixel': px[pk], 'od': v[pk], 'prominence': prop['prominences'],
                          'width_px': prop['widths']})
    print(lines.round(3).to_string(index=False))
    return lines
# sig_roi of the calibration run from the loading cell above: RUN = 58312, DARK = 58313, ANGLE_FINE,
# ROI_LOAD = dict(marana_dim_1=slice(1050, 1569), marana_dim_2=slice(120, 1349))   (suggested ROI of 58312)
cal_spec = scan_spectra(sig_roi, ROW_STAT='median', SKIP=5)          # reads all shots of the ROI once
CAL_METHOD = 'savgol'    # 'savgol' (ln S, keeps the SASE envelope), 'gauss', 'fourier': see markdown
CAL_WIDTH = 15           # px: between line width (~10 px) and SASE envelope (~30 px sigma)
CAL_PROM = 0.02          # minimal prominence of a line in the mean OD

cal_od = pseudo_od(cal_spec, METHOD=CAL_METHOD, WIDTH_PX=CAL_WIDTH, N_ITER=5, MIN_FRAC=0.2)
cal_lines = show_pseudo_od(cal_spec, cal_od, PROM=CAL_PROM)
print(cal_od['od'].attrs)
