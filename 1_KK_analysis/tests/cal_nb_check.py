import matplotlib; matplotlib.use("Agg")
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
import time; _t0=time.time()
_n=[0]
def _save():
    _n[0]+=1; plt.gcf().savefig(f'{P}/db/plots/cal_nb_check_{_n[0]}.png', dpi=60); plt.close('all'); print(f'[plot {_n[0]}, {time.time()-_t0:.0f} s]', flush=True)
plt.show=_save
REGION_COLORS = dict(signal='tab:orange', between='lightgrey', reference='tab:cyan')


def marana_load_rotated_roi(
        RUN:np.ndarray|int,
        RUN_BG:np.ndarray|int|None = None,
        ANGLE_DEG:float|None = None,
        ROI:dict|None = None,
        REGIONS:dict|None = None,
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
    REGIONS:   optional, dict(signal=slice, between=slice, reference=slice) along marana_dim_1 of the ROTATED frame,
               inside the ROI (each entry optional): signal lobe (through the gas), the gap, reference lobe (past
               the gas). Drawn in panel 2 and the profile, stored in sig.attrs['regions'];
               marana.split_regions(sig, REGIONS) cuts sig into them. Needed for the calibration.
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
    regions = marana.check_regions(REGIONS, ROI)
    sig.attrs['regions'] = str({k: (v.start, v.stop) for k, v in regions.items()})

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
        for k, s_ in regions.items():                           # regions: rows, across the energy range of the ROI
            c_ = REGION_COLORS.get(k, 'w')
            _box(ax_im, {d1: s_, d2: show[d2]}, ec=c_, ls='-', lw=1.5, label=f'{k} {s_.start}:{s_.stop}')
            ax_p1.axhspan(s_.start, s_.stop, color=c_, alpha=0.25)
            ax_p1.text(0.98, (s_.start + s_.stop) / 2, k, transform=ax_p1.get_yaxis_transform(), ha='right',
                       va='center', fontsize=8, color=c_)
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
            lines += [f'region {k}: {d1} {s_.start}:{s_.stop}' for k, s_ in regions.items()] or                      ['no REGIONS given (signal / between / reference along ' + d1 + ')']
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

# ---- b391de65
print("---- b391de65", f"[{time.time()-_t0:.0f} s]", flush=True)
import importlib; importlib.reload(marana)
import energy_cal as ec      # packages/energy_cal.py: the whole calibration
importlib.reload(ec)         # after changes in the package

RUN = 58389                  # shown below (any run of the set)
# RUN = 58404
DARK = None              # a run number: use this run as background. None: take it from the run table (DARK_SOURCE)
# DARK = 58342              # a run number: use this run as background. None: take it from the run table (DARK_SOURCE)
ANGLE_FINE = 79.82259560161329

ROI_LOAD = None
# ROI_LOAD = dict(marana_dim_1=slice(1000, 1550), marana_dim_2=slice(550, 1350))
# ROI_LOAD =  dict(marana_dim_1=slice(1350, 1500), marana_dim_2=slice(650, 1200))
ROI_LOAD = dict(marana_dim_1=slice(1100, 1560), marana_dim_2=slice(650, 1350))     # total ROI (Sunday, both lobes)
REGIONS = dict(                    # along marana_dim_1 (rotated), inside ROI_LOAD; each optional, None to leave out
    signal=slice(1130, 1320),      # signal lobe: through the gas
    between=slice(1320, 1505),     # gap between the lobes
    reference=slice(1505, 1540),   # reference lobe: past the gas
)

# runs of the calibration (same day / filter / camera mode as RUN)
UND_RUNS = [58389]           # undulator scans: 58389 23.6-24.6 eV nominal, 0.02 eV steps, 11 passes, 458 mbar
UND_REGION = 'reference'     # the signal region passes the gas: lines cut into it, its centroid is biased
LINE_RUNS = [                # (run or scan with gas, 0 mbar run / scan with the same undulator settings or None)
    (58402, 58405),          # 100 mbar, 24.4 eV nominal
    (58401, 58405),          # 50 mbar, 24.4 eV nominal
    (58413, None),           # 25 mbar, 25.0 eV nominal: no 0 mbar run at 25 eV
]

sig_roi = marana_load_rotated_roi(RUN, DARK, ANGLE_DEG=ANGLE_FINE, ROI=ROI_LOAD, REGIONS=REGIONS, VMIN=None, VMAX=None)   # DARK, ANGLE_FINE from above
sig_parts = marana.split_regions(sig_roi, REGIONS)     # lazy Dataset: signal / between / reference

SETUP = ec.make_setup(ANGLE_FINE, sig_roi.attrs['bg'], ROI_LOAD, REGIONS)   # dark as resolved by the loader
assert {'signal', 'reference'} <= set(SETUP['regions']), 'the calibration needs REGIONS signal and reference'

# ---- cal_step1
print("---- cal_step1", f"[{time.time()-_t0:.0f} s]", flush=True)
und_pts = ec.undulator_points(UND_RUNS, SETUP, region=UND_REGION)    # one point per (scan, step, pass)
slope = ec.fit_slope(und_pts)                                        # preview: undulator only
und_maps = ec.step_maps(UND_RUNS, SETUP, region=UND_REGION)          # mean spectrum per undulator position
print(f'{len(und_pts)} (step, pass) points of {UND_RUNS}; k = {slope["k_nm_per_px"]:.6f} nm/px, '
      f'rms {slope["rms_px"]:.2f} px, {slope["n_dropped"]} dropped')
ec.plot_step1(und_pts, slope, und_maps, norm=True)                   # norm: each map row / its max
plt.show()

# ---- cal_step2
print("---- cal_step2", f"[{time.time()-_t0:.0f} s]", flush=True)
ods = ec.od_runs(LINE_RUNS, SETUP)
for run, d in ods.items():
    print(f'{run}: {d["mbar"] or float("nan"):.0f} mbar, 0 mbar run {d["ref0"]}, {d["n_shots"]} shots used, '
          f'{d["n_saturated"]} saturated left out' + (', scan' if d['is_scan'] else ''))

LINES = {                    # line: pixel guess (None: where the undulator calibration puts it)
    '1s3p': None,
    '1s4p': None,
}
ec.plot_lines(ods, ec.slope_cal(slope), LINES)
plt.show()

# ---- cal_fit_lines
print("---- cal_fit_lines", f"[{time.time()-_t0:.0f} s]", flush=True)
LINE_HALF = 25               # fit window +- px (also +- 5 px around it for the systematic error)
EXCLUDE = []                 # (run, line) pairs not to use in the calibration, e.g. [(58413, '1s4p')]

found, line_fits = ec.fit_line_positions(ods, LINES, ec.slope_cal(slope), half=LINE_HALF)
if len(found):
    found.loc[[(r, l) in EXCLUDE for r, l in zip(found.run, found.line)], 'use'] = False
    print(found.drop(columns=['E_eV']).round(2).to_string(index=False))
    ec.plot_line_fits(ods, found, line_fits, ec.slope_cal(slope))
    plt.show()

# ---- cal_comb
print("---- cal_comb", f"[{time.time()-_t0:.0f} s]", flush=True)
cal, und_res, line_res = ec.fit_joint(und_pts, found)
print(f'lambda = {cal["coef_nm"][1]:.5f} nm + ({cal["coef_nm"][0]:.7f} nm/px) x (px - {cal["px0"]:.0f}):  '
      f'{cal["dE_per_px_meV"]:.3f} meV/px at px {cal["px_ref"]:.0f}')
print(f'undulator formula: {cal["undulator_offset_meV"]:+.1f}'
      + (f' +- {cal["undulator_offset_err_meV"]:.1f}' if cal['undulator_offset_err_meV'] else ' (fixed, no lines)')
      + f' meV;  undulator rms {cal["rms_undulator_px"]:.2f} px;  chi2_red {cal["chi2_red"]:.2f}')
if len(line_res):
    print(line_res[['run', 'line', 'px', 'err_px', 'cal_px', 'resid_px', 'resid_meV', 'use']].round(2).to_string(index=False))
ec.plot_final(cal, und_res, line_res, ods)
plt.show()

# ---- cal_save
print("---- cal_save", f"[{time.time()-_t0:.0f} s]", flush=True)
NAME = 'test_nb_sunday'           # one name per configuration (day / filter / camera mode)
OVERWRITE = True             # False: an existing NAME is kept (error instead)

settings = ec.make_settings(NAME, SETUP, cal, und_runs=UND_RUNS, und_region=UND_REGION, line_runs=LINE_RUNS,
                            lines=LINES, found=line_res, slope=slope)
print('saved', ec.save(settings, overwrite=OVERWRITE))
ec.describe(NAME)

# ---- cal_use
print("---- cal_use", f"[{time.time()-_t0:.0f} s]", flush=True)
RUN_CAL = 58400              # any run
REGIONS_CAL = None           # None: the saved regions; or dict(signal=slice(..), reference=slice(..), ...)
ROI_CAL = None               # None: the saved ROI; or dict(marana_dim_1=slice(..), energy=(e_lo, e_hi)) / marana_dim_2=slice

print(ec.available())
run_ds = ec.load_run(RUN_CAL, NAME, regions=REGIONS_CAL, roi=ROI_CAL, plot=True)   # lazy; plot: mean frame
plt.show()
print(run_ds)

# ---- cal_look
print("---- cal_look", f"[{time.time()-_t0:.0f} s]", flush=True)
# quick look: mean spectrum of signal and reference over the first N shots that are not saturated
N_LOOK = 500

sub = run_ds.isel(train_id=slice(0, N_LOOK))
ok = ~sub.saturated.compute()
s_ = sub.signal.where(ok, drop=True).mean(('train_id', 'marana_dim_1_signal')).compute()
r_ = sub.reference.where(ok, drop=True).mean(('train_id', 'marana_dim_1_reference')).compute()
fig, ax = plt.subplots(1, 2, figsize=(16, 4.5), layout='constrained')
ax[0].plot(s_.photon_energy, s_, label='signal'); ax[0].plot(r_.photon_energy, r_, label='reference')
ax[0].set(xlabel='photon energy (eV)', ylabel='counts (mean over rows and shots)',
          title=f'run {RUN_CAL}: {int(ok.sum())} shots, {float(sub.mbar.median()):.0f} mbar'); ax[0].legend()
with np.errstate(divide='ignore', invalid='ignore'):
    ax[1].plot(s_.photon_energy, (s_ / r_).where(r_ > 0.15 * r_.max()))
for k, e in ec.HE_LINES.items():
    if float(s_.photon_energy.min()) < e < float(s_.photon_energy.max()):
        ax[1].axvline(e, color='r', ls=':', lw=1)
ax[1].set(xlabel='photon energy (eV)', ylabel='signal / reference', title='ratio (arm transfer function not divided out)')
plt.show()
print("ok")
