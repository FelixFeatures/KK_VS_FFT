import matplotlib; matplotlib.use("Agg")
# packages/*.py (marana, background, ...) are re-imported when changed: no kernel restart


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
import analysis as an  # packages/analysis.py: cached steps of this notebook + the background worker

CMAP = 'nipy_spectral'
HC = 1239.84198        # eV nm
import time; _t0=time.time()
_n=[0]
def _save():
    _n[0]+=1; plt.gcf().savefig(f'{P}/db/plots/bg_check_{_n[0]}.png', dpi=55); plt.close('all'); print(f'[plot {_n[0]}, {time.time()-_t0:.0f} s]', flush=True)
plt.show=_save
plt.savefig=lambda *a, **k: None

# ---- c98e5cde
print("---- c98e5cde", flush=True)
import importlib
import energy_cal as ec
importlib.reload(marana); importlib.reload(ec); importlib.reload(an)   # the package versions on jhub

SETTINGS = 'plan1'           # saved calibration settings (ec.available())
PAIRS = [                    # (gas run, 0 mbar run) for the whole analysis: Sunday, 24.4 eV nominal, filter F5
    (58403, 58405),          # 10 mbar
    (58400, 58405),          # 25 mbar
    (58401, 58405),          # 50 mbar
    (58402, 58405),          # 100 mbar
]
WITH_VAC = True              # the 0 mbar runs also in the shot plots and the FFT below
ROI_A = dict(marana_dim_1=slice(1100, 1600), marana_dim_2=slice(650, 1200))   # one ROI for all runs; None: saved;
                             # marana_dim_2 also as energy=(e_lo, e_hi) in eV
REGIONS_A = dict(            # one set of regions for all runs, rows along marana_dim_1 (rotated); None: saved
    signal=slice(1100, 1360),      # signal lobe: through the gas
    between=slice(1360, 1460),     # gap between the lobes
    reference=slice(1500, 1580),   # reference lobe: past the gas
)
DARK_A = None                # None: saved dark; or a run number
REGION = 'between'           # region for the shot plots and the FFT: 'signal', 'between' or 'reference'
VMIN_A, VMAX_A = None, 200   # colour limits of the overview plot (counts); None: 1st / 99.5th percentile
RECOMPUTE_A = False          # True: mean frames + per-train values read anew (caches overwritten)
POOL = 'auto'                # other pressures of the same series (same 0 mbar run), computed in the background:
                             # 'auto' = from the run table, or a list of (gas run, 0 mbar run), [] = none
ADD_POOL = True              # pool runs whose products are all cached (current settings) join PAIRS: free plots
BACKGROUND = False            # background worker on the jhub node (db/analysis/worker.log; stop: an.stop_worker())

ec.describe(SETTINGS)
SETUP_A, CAL = ec.load_setup(SETTINGS)
SETUP_RUNS = ec.make_setup(SETUP_A['angle'], DARK_A or SETUP_A['dark'],              # the one setup of the analysis
                           ec._roi_px(ROI_A, CAL) if ROI_A else SETUP_A['roi'],
                           REGIONS_A or SETUP_A['regions'], name=SETTINGS)
POOL_PAIRS = an.pool_pairs(PAIRS) if POOL == 'auto' else list(POOL)
an.publish('load', setup=SETUP_RUNS, cal=SETTINGS, pairs=PAIRS, pool=POOL_PAIRS)  # -> background worker
if BACKGROUND:
    an.ensure_worker()
an.status(PAIRS, POOL_PAIRS)
if ADD_POOL:
    ready = an.ready_runs()
    PAIRS = list(PAIRS) + [p for p in POOL_PAIRS if p[0] in ready and p[1] in ready]
RUNS = list(dict.fromkeys(r for g, v in PAIRS for r in ((g, v) if WITH_VAC else (g,))))
ds_runs = {r: ec.load_run(r, SETUP_RUNS, CAL, recompute=RECOMPUTE_A) for r in RUNS}  # lazy
# ec.plot_run(RUNS, SETUP_RUNS, CAL, vmin=VMIN_A, vmax=VMAX_A, recompute=RECOMPUTE_A)  # mean over the runs
plt.show()


region_da = an.region_da                             # one region of a load_run Dataset
sig_rois = {r: region_da(ds_runs[r], REGION) for r in RUNS}
for r, da in sig_rois.items():
    print(f'run {r}: {float(np.nanmedian(da.mbar)):6.1f} mbar, {da.sizes["train_id"]} shots, region {REGION} '
          f'{da.sizes["marana_dim_1"]} x {da.sizes["marana_dim_2"]} px, '
          f'{float(da.photon_energy.min()):.3f} .. {float(da.photon_energy.max()):.3f} eV')

# ---- 2464ab70
print("---- 2464ab70", flush=True)
H_EVFS = 4.135667696         # Planck constant, eV fs: time (fs) = frequency (cycles / eV) x H_EVFS


def axis_label(dim):
    """Axis label with unit: pixel axes (marana_dim_1 / _2) in px, a uniform energy grid in eV."""
    return 'photon energy (eV)' if dim == 'photon_energy' else f'{dim} (px)'


SHOW_PX = True               # all energy axes: photon energy (eV) at the bottom, pixel (marana_dim_2) on top; False: eV only


def px_top(ax, show_px=None):
    """Pixel axis (marana_dim_2) on top of an axis that is in photon energy (eV), via the calibration CAL."""
    if not (SHOW_PX if show_px is None else show_px) or 'CAL' not in globals():
        return None
    with np.errstate(divide='ignore', invalid='ignore'):
        sec = ax.secondary_xaxis('top', functions=(lambda e: ec.pixel(CAL, e), lambda p: ec.energy(CAL, p)))
    sec.set_xlabel('marana_dim_2 (px)')
    return sec


def energy_axis(ax, da, dim, show_px=None):
    """x axis over ``dim`` with photon energy (eV) at the bottom and pixels on top (SHOW_PX).
    dim = photon_energy (uniform energy grid): eV is the axis itself, pixels on top via CAL.
    dim = marana_dim_2 (pixels) with a photon_energy coordinate: the pixel ticks move to the top (or are hidden),
    eV becomes a secondary axis at the bottom. Nothing without an energy coordinate."""
    from matplotlib.ticker import MaxNLocator
    show_px = SHOW_PX if show_px is None else show_px
    if dim == 'photon_energy':
        ax.set_xlabel('photon energy (eV)')
        return px_top(ax, show_px)
    if 'photon_energy' not in da.coords or dim not in da['photon_energy'].dims:
        return None
    px = da[dim].values.astype(float); E = np.asarray(da['photon_energy'].values, float)
    o = np.argsort(px)
    sec = ax.secondary_xaxis('bottom', functions=(lambda x: np.interp(x, px[o], E[o]),
                                                   lambda e: np.interp(e, np.sort(E), px[np.argsort(E)])))
    sec.set_xlabel('photon energy (eV)')
    sec.xaxis.set_major_locator(MaxNLocator(5))                      # few ticks: readable on narrow panels
    ax.xaxis.tick_top(); ax.xaxis.set_label_position('top')
    if not show_px:
        ax.tick_params(axis='x', top=False, labeltop=False); ax.set_xlabel('')
    return sec


def show_2D(da, FRAMES=None, vmin=None, vmax=None, cmap=None, ncol=3, titles=None, suptitle=''):
    """Image(s) of a (train_id, marana_dim_1, marana_dim_2) DataArray (e.g. sig_roi), in its pixel coordinates.

    FRAMES:  what to show, one panel each if a list:
               None         -> mean over all shots
               int          -> single shot at that position (0 = first shot, -1 = last)
               slice        -> mean over those shots, e.g. slice(0, 500)
               list         -> one panel per entry, e.g. [None, 0, 5000, slice(0, 100)]
             A 2D DataArray (no train_id) is shown as it is.
    vmin, vmax: color limits (counts), shared by all panels; None: 5th / 95th percentile of the shown image(s).
    cmap:    colormap; None: CMAP.
    titles:  list of panel titles; None: automatic (shot number + train_id, or how many shots are averaged).
    """
    cmap = CMAP if cmap is None else cmap
    d1, d2 = da.dims[-2:]
    many = isinstance(FRAMES, (list, tuple))
    sel = list(FRAMES) if many else [FRAMES]

    imgs, auto = [], []
    for f in sel:
        if 'train_id' not in da.dims:                            # already one frame
            img, t = da, '2D frame'
        elif isinstance(f, (int, np.integer)):                   # single shot
            img = da.isel(train_id=int(f))
            t = f'shot {int(f)} (train_id {int(img.train_id)})'
        else:                                                    # mean over all / a slice of shots
            sub = da if f is None else da.isel(train_id=f)
            img = sub.mean('train_id')
            t = f'mean over {sub.sizes["train_id"]} shots'
        imgs.append(img.astype('float32').compute())             # dask -> numbers (the mean reads all shots)
        auto.append(t)
    titles = auto if titles is None else ([titles] if isinstance(titles, str) else titles)

    p_lo, p_hi = np.nanpercentile(np.concatenate([i.values.ravel() for i in imgs]), [5, 95])
    lo = p_lo if vmin is None else vmin
    hi = p_hi if vmax is None else vmax

    n = len(imgs)
    ncol = min(ncol, n)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.5 * ncol, 4.5 * nrow), squeeze=False)
    for ax, img, t in zip(axs.flat, imgs, titles):
        im = img.plot.imshow(ax=ax, cmap=cmap, vmin=lo, vmax=hi, add_colorbar=False)
        fig.colorbar(im, ax=ax, label='counts')
        ax.set(title=t, xlabel=axis_label(d2), ylabel=axis_label(d1))
        energy_axis(ax, img, d2)                                 # eV bottom, px top
    for ax in axs.flat[n:]:
        ax.axis('off')
    if not suptitle and 'run' in da.attrs:
        suptitle = (f'run {da.attrs["run"]} - bg {da.attrs.get("bg", "?")}'
                    + (f' - region {da.attrs["region"]}' if da.attrs.get('region') else ''))
    fig.suptitle(f'{suptitle}   (color {lo:.1f} .. {hi:.1f}'
                 f'{", 5-95 %" if vmin is None and vmax is None else ""})')
    fig.tight_layout()
    return fig

# ---- f4838572
print("---- f4838572", flush=True)
import xarray as xr

SHOTS = [124]                # one column each: int = single shot (position, -1 = last), slice = mean over those
                             # shots, None = mean over all shots; e.g. [None, 124, slice(0, 500)]
VMIN_S, VMAX_S = None, None  # colour limits (counts), shared by all panels; None: 5th / 95th percentile of all
RECOMPUTE_S = False          # True: compute the images anew (cache overwritten)
an.publish('shots', region=REGION, shots=SHOTS)


def shot_image(r, da, f):
    """(image DataArray with photon_energy, title) of one SHOTS entry: an.shot_image, cached in db/shot_frames/."""
    img, title = an.shot_image(r, da, f, SETUP_RUNS, recompute=RECOMPUTE_S)
    coords = {k: da[k] for k in ('marana_dim_1', 'marana_dim_2')}
    if 'photon_energy' in da.coords:
        coords['photon_energy'] = da['photon_energy']
    return xr.DataArray(img, dims=('marana_dim_1', 'marana_dim_2'), coords=coords), title


imgs = {(r, i): shot_image(r, da, f) for r, da in sig_rois.items() for i, f in enumerate(SHOTS)}
allv = np.concatenate([im.values.ravel() for im, _ in imgs.values()])
lo = np.nanpercentile(allv, 5) if VMIN_S is None else VMIN_S
hi = np.nanpercentile(allv, 95) if VMAX_S is None else VMAX_S

fig, axs = plt.subplots(len(sig_rois), len(SHOTS), figsize=(5.5 * len(SHOTS) + 1, 3.4 * len(sig_rois)),
                        squeeze=False, layout='constrained', sharex=True, sharey=True)
for row, (r, da) in zip(axs, sig_rois.items()):
    mbar = float(np.nanmedian(da.mbar))
    for i, ax in enumerate(row):
        im_, title = imgs[r, i]
        im = im_.plot.imshow(ax=ax, cmap='viridis', vmin=lo, vmax=hi, add_colorbar=False)
        ax.set(title=f'{r} ({mbar:.0f} mbar): {title}', xlabel='', ylabel='')
        ax.title.set_fontsize(9)
for ax in axs[:, 0]:
    ax.set_ylabel(axis_label('marana_dim_1'))
for j, ax in enumerate(axs[-1]):                                     # eV at the bottom of the last row
    energy_axis(ax, imgs[list(sig_rois)[-1], j][0], 'marana_dim_2', show_px=False)
for j, ax in enumerate(axs[0]):                                      # pixels on top of the first row
    if SHOW_PX:
        ax.xaxis.tick_top(); ax.tick_params(axis='x', top=True, labeltop=True)
        ax.xaxis.set_label_position('top'); ax.set_xlabel(axis_label('marana_dim_2'))
fig.colorbar(im, ax=axs, label='counts', shrink=0.8)
fig.suptitle(f'region {REGION}, dark {SETUP_RUNS["dark"]}   (colour {lo:.1f} .. {hi:.1f}'
             f'{", 5-95 %" if VMIN_S is None and VMAX_S is None else ""})')
plt.show()

# ---- fft2fn
print("---- fft2fn", flush=True)
importlib.reload(an)
# hann_fft2(da, FRAMES, SUBTRACT_MEAN, PAD_POW2, AVERAGE, run=, setup=, uniform_e=, recompute=): Hann window + 2D FFT
# of single shots / means; incoherent = mean(|FFT|) over the single shots, coherent = |FFT of the mean frame|.
# With run + setup the images and mean |FFT| come from the caches (db/shot_frames, db/fft_abs) that the background
# worker fills. Code: packages/analysis.py (shared with the worker).
hann_fft2 = an.hann_fft2

# ---- fft2show
print("---- fft2show", flush=True)
def show_hann_fft2(res, FMAX=0.5, cmap=None, suptitle='', FY_BAND=None):
    """Plot the result of hann_fft2: one row per frame, columns shot | shot x Hann | log10 |FFT|^2.
    One colorbar per column (shared by all rows). FY_BAND = (lo, hi): band-pass along marana_dim_1 (cycles/px),
    drawn as two horizontal lines in the FFT panel. FMAX: zoom of the FFT panel to |frequency| <= FMAX x Nyquist
    on both axes (1: full range). Axes: frames in px with photon energy (eV) on top (pixel axis) or in eV (uniform
    energy grid); FFT: time (fs) at the bottom, cycles/px on top (SHOW_PX), the conjugates of eV and px. Exact are
    t = f x h on the uniform grid and cycles/px on the pixel axis; the other one goes via the mean dispersion
    (|dE/dpx| varies by a few % across the range).
    """
    cmap = CMAP if cmap is None else cmap
    shot, win, power = res['shot'], res['windowed'], res['power']
    d1, d2 = shot.dims[-2:]
    n = shot.sizes['frame']
    logp = np.log10(power + power.max() * 1e-12)                       # avoid log(0)
    dx1, dx2 = power.attrs.get('step', (1.0, 1.0))
    u2 = power.attrs.get('unit', (d1, 'px'))[1]
    n1max, n2max = FMAX * 0.5 / dx1, FMAX * 0.5 / dx2
    zoom = logp.sel(freq_1=slice(-n1max, n1max), freq_2=slice(-n2max, n2max))
    epp = power.attrs.get('eV_per_px')                                 # mean |dE/dpx| (eV/px)
    if u2 == 'eV' and not epp and 'CAL' in globals():                  # uniform energy grid: from the calibration
        E_ = shot['photon_energy'].values; px_ = ec.pixel(CAL, E_)
        epp = float(np.median(np.abs(np.diff(E_) / np.diff(px_))))

    cols = [(shot, 'shot', np.nanpercentile(shot, [1, 99.5]), 'counts'),
            (win, 'frame x Hann', np.nanpercentile(win, [0.5, 99.5]), 'counts'),
            (zoom, 'log10 |FFT|^2', np.nanpercentile(zoom, [50, 99.99]), 'log10 |FFT|^2')]
    fig, axs = plt.subplots(n, 3, figsize=(17, 4.6 * n), squeeze=False, layout='constrained')
    for c, (data, name, (lo, hi), label) in enumerate(cols):
        for r in range(n):
            im = data.isel(frame=r).plot.imshow(ax=axs[r, c], cmap=cmap, vmin=lo, vmax=hi, add_colorbar=False)
            axs[r, c].set_title(f'{name}\n{res["titles"][r]}', fontsize=9)
            if c == 2:
                ax_ = axs[r, c]
                ax_.set(ylabel=f'frequency along {d1} (cycles/px)')
                ax_.axhline(0, color='w', lw=0.4, alpha=0.5); ax_.axvline(0, color='w', lw=0.4, alpha=0.5)
                for yb in (FY_BAND or ()):                             # band-pass along marana_dim_1
                    ax_.axhline(yb, color='w', lw=1.2, ls='--')
                # like the energy axes: bottom time (fs) = conjugate of eV, top cycles/px = conjugate of px (SHOW_PX)
                if u2 == 'eV':                                         # f in cycles/eV: time exact, cycles/px approx.
                    sec = ax_.secondary_xaxis('bottom', functions=(lambda f: f * H_EVFS, lambda t: t / H_EVFS))
                    sec.set_xlabel('time (fs)')
                    if SHOW_PX and epp:
                        top = ax_.secondary_xaxis('top', functions=(lambda f, e=epp: f * e, lambda q, e=epp: q / e))
                        top.set_xlabel(f'frequency along marana_dim_2 (cycles/px), approx.: {1e3 * epp:.2f} meV/px')
                    ax_.tick_params(axis='x', bottom=False, labelbottom=False); ax_.set_xlabel('')
                elif epp:                                              # f in cycles/px: exact, time approx.
                    sec = ax_.secondary_xaxis('bottom', functions=(lambda f, e=epp: f / e * H_EVFS,
                                                                   lambda t, e=epp: t * e / H_EVFS))
                    sec.set_xlabel(f'time (fs), approx.: mean {1e3 * epp:.2f} meV/px')
                    ax_.xaxis.tick_top(); ax_.xaxis.set_label_position('top')
                    ax_.set_xlabel(f'frequency along {d2} (cycles/px)')
                    if not SHOW_PX:
                        ax_.tick_params(axis='x', top=False, labeltop=False); ax_.set_xlabel('')
                else:                                                  # no calibration: pixels only
                    ax_.set_xlabel(f'frequency along {d2} (cycles/px)')
            else:
                axs[r, c].set(xlabel=axis_label(d2), ylabel=axis_label(d1))
                energy_axis(axs[r, c], data, d2)                       # eV bottom, px top
        fig.colorbar(im, ax=axs[:, c], label=label, shrink=0.9)          # one colorbar per column
    if not suptitle and 'run' in res['shot'].attrs:
        suptitle = f'run {res["shot"].attrs["run"]}' + (f', region {res["shot"].attrs["region"]}'
                                                         if res['shot'].attrs.get('region') else '')
    p = power.attrs
    fig.suptitle(f'{suptitle}  Hann window + 2D FFT  (ROI {p["roi_shape"][0]} x {p["roi_shape"][1]} px, '
                 f'zero-padded to {p["pad"][0]} x {p["pad"][1]})')
    return fig

# ---- fft2use
print("---- fft2use", flush=True)
FFT_RUNS = RUNS              # runs to transform (one figure each), e.g. [58402]
FFT_REGION = "reference"          # region for the FFT: 'signal', 'between', 'reference' (REGION: the one loaded above)
FFT_FRAMES = [
    None,                    # all shots of the run
    # slice(100, 300),       # these shots
    # 132,                   # single shot
]
# FFT_AVERAGE = 'incoherent'   # 'incoherent': mean(|FFT|) over the shots; 'coherent': |mean(FFT)| (= FFT of the mean frame)
FFT_AVERAGE = 'coherent'        # 'power': FFT of every shot, mean |FFT|^2 (incoherent); 'coherent': FFT of the mean frame
FY_BAND = (0.10, 0.26)       # band-pass along marana_dim_1 (cycles/px): lower / upper line, around the +1 sideband
FFT_ZOOM = 1.0               # show |frequency| <= FFT_ZOOM x Nyquist on both axes (1: full range)
FFT_UNIFORM_E = False        # True: energy axis resampled to a uniform photon-energy grid first (ec.to_uniform):
                             # frequency in cycles / eV <-> time; damps fringes near the pixel Nyquist (period < ~5 px)

RECOMPUTE_FFT = False        # True: images and mean |FFT| computed anew (caches overwritten)
an.publish('fft', region=FFT_REGION, frames=FFT_FRAMES, average=FFT_AVERAGE, uniform_e=FFT_UNIFORM_E,
           pad_pow2=False)

fft_res = {}
for r in FFT_RUNS:
    fft_da = sig_rois[r] if FFT_REGION == REGION else region_da(ds_runs[r], FFT_REGION)
    if FFT_UNIFORM_E:
        fft_da = an.uniform(fft_da, CAL)
    fft_res[r] = hann_fft2(fft_da, FFT_FRAMES, SUBTRACT_MEAN=False, PAD_POW2=False, AVERAGE=FFT_AVERAGE,
                           run=r, setup=SETUP_RUNS, uniform_e=FFT_UNIFORM_E, recompute=RECOMPUTE_FFT)
    fft_res[r]['shot'].attrs.update(run=r, region=FFT_REGION)
    _ = show_hann_fft2(fft_res[r], FMAX=FFT_ZOOM, FY_BAND=FY_BAND)
    plt.savefig(f'fft_run{r}_region{FFT_REGION}.png', dpi=200)
    plt.show()
    # break

# ---- fpa_bp
print("---- fpa_bp", flush=True)
# band-pass + inverse FFT per single shot -> complex fringe signal c(y, E): phase and amplitude per run
# uses FFT_RUNS, FFT_REGION, FFT_UNIFORM_E, FY_BAND (cells above). One pass over the shots gives both averages,
# cached in db/phase_sums/ per run and region (an.phase_sums, also filled by the background worker); the sideband
# (+ in the cut |FFT|) is the maximum inside FY_BAND of |FFT of the region's mean frame|.
import xarray as xr

PH_FRAMES = None             # shots used: None = all, or a slice, e.g. slice(0, 2000)
PH_AVERAGE = None            # toggle, no recomputation: None / 'coherent' = plain mean of c (= c of the mean frame);
                             # 'piston' = per shot the common phase removed, then averaged
PH_DELAY_RAMP = True         # toggle, no recomputation: True = spectral phase ramp of the sideband delay removed
                             # (x exp(-2 pi i f2 x), f2 = sideband position along marana_dim_2); False = kept
RECOMPUTE_PH = False         # True: computed anew (cache overwritten)
EDGE_ROWS = 5                # rows at the top and bottom not used (circular FFT + band filter mix the two edges)
MASK_FRAC = 0.05             # phase shown where |c| > MASK_FRAC x max |c|
an.publish('phase', region=FFT_REGION, band=FY_BAND, frames=PH_FRAMES, uniform_e=FFT_UNIFORM_E)

ph_res = {}
for r in FFT_RUNS:
    da = sig_rois[r] if FFT_REGION == REGION else region_da(ds_runs[r], FFT_REGION)
    if FFT_UNIFORM_E:
        da = an.uniform(da, CAL)
    d1, d2 = da.dims[-2:]
    n1, n2 = da.sizes[d1], da.sizes[d2]
    S = an.phase_sums(r, da, SETUP_RUNS, FY_BAND, PH_FRAMES, FFT_UNIFORM_E, recompute=RECOMPUTE_PH)
    (f1, f2), (dx1, dx2), ns = S['sideband'], S['dx'], S['ns']
    C = S['Cp'] if PH_AVERAGE == 'piston' else S['C']
    if PH_DELAY_RAMP:                                                  # same factor for every shot
        C = C * an.delay_ramp(n2, dx2, f2)

    coords = {d1: da[d1].values, d2: da[d2].values}
    if 'photon_energy' in da.coords and d2 != 'photon_energy':
        coords['photon_energy'] = (d2, da['photon_energy'].values)
    Cda = xr.DataArray(C, dims=(d1, d2), coords=coords)
    ok = np.abs(C) > MASK_FRAC * np.abs(C).max()
    ok[:EDGE_ROWS] = False; ok[n1 - EDGE_ROWS:] = False
    pool = np.where(ok, C, 0).sum(0)                                   # rows summed (complex): weighted by |c|
    epp = (float(np.median(np.abs(np.diff(da['photon_energy'].values))))
           if 'photon_energy' in da.coords and d2 != 'photon_energy' else None)
    ph_res[r] = dict(c=Cda, valid=xr.DataArray(ok, dims=(d1, d2), coords=coords),
                     cut=np.fft.fftshift(S['A']), f1=np.fft.fftshift(np.fft.fftfreq(n1, dx1)),
                     f2=np.fft.fftshift(np.fft.fftfreq(n2, dx2)), sideband=(f1, f2), n_shots=ns, pool=pool,
                     average=PH_AVERAGE or 'coherent', band=FY_BAND, region=FFT_REGION, eV_per_px=epp,
                     delay_ramp=PH_DELAY_RAMP)
    print(f'run {r}, region {FFT_REGION}: {ns} shots, sideband at {f1:.4f} cycles/px (dim_1), {f2:+.4f} cycles/'
          f'{"eV" if d2 == "photon_energy" else "px"} (dim_2)')

fig, axs = plt.subplots(len(ph_res), 4, figsize=(21, 3.9 * len(ph_res)), squeeze=False, layout='constrained')
for (r, d), ax in zip(ph_res.items(), axs):
    C, ok = d['c'], d['valid']
    d1, d2 = C.dims
    # 1) cut spectrum: mean |FFT x band filter| over the single shots
    cut = np.log10(d['cut'] ** 2 + (d['cut'] ** 2).max() * 1e-12)
    lo = np.nanpercentile(cut[d['cut'] > 0], 50)
    im = ax[0].imshow(cut, origin='lower', aspect='auto', cmap=CMAP, vmin=lo, vmax=cut.max(),
                      extent=[d['f2'][0], d['f2'][-1], d['f1'][0], d['f1'][-1]])
    fig.colorbar(im, ax=ax[0], label='log10 (mean |FFT x H|)^2')
    ax[0].plot(*d['sideband'][::-1], 'w+', ms=10)
    for yb in d['band']:
        ax[0].axhline(yb, color='w', lw=1, ls='--')
    ax[0].set(ylabel=f'frequency along {d1} (cycles/px)',
              title=f'run {r}, {d["region"]}: cut |FFT| ({d["n_shots"]} single shots)')
    if d2 == 'photon_energy':                                          # time (fs) at the bottom: t = f x h
        sec = ax[0].secondary_xaxis('bottom', functions=(lambda f: f * H_EVFS, lambda t: t / H_EVFS))
        sec.set_xlabel('time (fs)')
        ax[0].tick_params(axis='x', bottom=False, labelbottom=False)
    elif d['eV_per_px']:                                               # pixel axis: via the mean dispersion
        e = d['eV_per_px']
        sec = ax[0].secondary_xaxis('bottom', functions=(lambda f, e=e: f / e * H_EVFS,
                                                         lambda t, e=e: t * e / H_EVFS))
        sec.set_xlabel(f'time (fs), approx.: mean {1e3 * e:.2f} meV/px')
        ax[0].xaxis.tick_top(); ax[0].xaxis.set_label_position('top')
        ax[0].set_xlabel(f'frequency along {d2} (cycles/px)')
        if not SHOW_PX:
            ax[0].tick_params(axis='x', top=False, labeltop=False); ax[0].set_xlabel('')
    else:
        ax[0].set_xlabel(f'frequency along {d2} (cycles/px)')
    # 2) phase map, 3) amplitude map
    im = xr.apply_ufunc(np.angle, C).where(ok).plot.imshow(ax=ax[1], cmap='twilight', vmin=-np.pi, vmax=np.pi,
                                                add_colorbar=False)
    fig.colorbar(im, ax=ax[1], label='phase (rad)')
    im = np.abs(C).plot.imshow(ax=ax[2], cmap='viridis', add_colorbar=False)
    fig.colorbar(im, ax=ax[2], label='|c| (counts)')
    ax[1].set_title(f'phase of c ({d["average"]} mean, delay ramp {"removed" if d["delay_ramp"] else "kept"})'); ax[2].set_title('amplitude |c|')
    for a in ax[1:3]:
        a.set(xlabel=axis_label(d2), ylabel=axis_label(d1))
        a.axhline(C[d1].values[EDGE_ROWS], color='w', lw=0.6, ls=':')
        a.axhline(C[d1].values[-EDGE_ROWS - 1], color='w', lw=0.6, ls=':')
        energy_axis(a, C, d2)
    # 4) rows pooled: amplitude spectrum and phase
    xE = C['photon_energy'].values if 'photon_energy' in C.coords else C[d2].values
    use = ok.values.any(0)
    amp = np.abs(d['pool']) / np.abs(d['pool']).max()
    ax[3].plot(xE, amp, 'k', lw=1, label='|c| pooled')
    ax[3].set(xlabel='photon energy (eV)', ylabel='|c| / max', title='rows pooled (complex sum)',
              xlim=(xE[use].min(), xE[use].max()) if use.any() else None)
    tw = ax[3].twinx()
    ph = np.full(len(xE), np.nan)
    if use.any():                                                      # unwrapped along E over the used columns
        ph[use] = np.unwrap(np.angle(d['pool'][use]))
        ph -= np.nanmedian(ph)
    d['phase_pool'] = ph
    tw.plot(xE, ph, color='C4', lw=1)
    tw.set_ylabel('phase, unwrapped, median 0 (rad)', color='C4')
    px_top(ax[3])
plt.show()

# ---- kk_sel
print("---- kk_sel", flush=True)
importlib.reload(marana); importlib.reload(ec); importlib.reload(an)

KK_PAIRS = PAIRS             # from the loading cell; or a sub-list, e.g. [(58402, 58405)]
KK_REGIONS = None            # None: the regions of the loading cell; or dict(signal=, between=, reference=)
I_RANGE = None               # reference intensity per shot (counts), (lo, hi), snapped to the bins; None: per pair the
                             # range both runs cover (10..90 % of each)
N_BLOCKS = 4                 # shot blocks per run, for the error band
RECOMPUTE_KK = False         # True: read the runs again (cache overwritten)

KK_SETUP = SETUP_RUNS if KK_REGIONS is None else dict(SETUP_RUNS, regions=marana.check_regions(KK_REGIONS,
                                                                                               SETUP_RUNS['roi']))
an.publish('kk', setup=KK_SETUP, n_blocks=N_BLOCKS)                 # -> background worker
kk_sums = {r: ec.intensity_sums(r, KK_SETUP, N_BLOCKS, recompute=RECOMPUTE_KK) for r in dict.fromkeys(np.ravel(KK_PAIRS))}

kk_win = {}
fig, axs = plt.subplots(1, len(KK_PAIRS), figsize=(4 * len(KK_PAIRS), 2.8), squeeze=False, layout='constrained')
for ax, (g, v) in zip(axs[0], KK_PAIRS):
    Ig, Iv = kk_sums[g].I_ref.values, kk_sums[v].I_ref.values
    if I_RANGE is None:
        lo = max(np.nanpercentile(Ig, 10), np.nanpercentile(Iv, 10))
        hi = min(np.nanpercentile(Ig, 90), np.nanpercentile(Iv, 90))
    else:
        lo, hi = I_RANGE
    kk_win[g] = ec.bin_window((lo, hi))
    ng = ec.select_sums(kk_sums[g], kk_win[g])[1]; nv = ec.select_sums(kk_sums[v], kk_win[g])[1]
    ax.hist(Ig[np.isfinite(Ig)], ec.I_EDGES, histtype='step', color='C0', label=f'{g} ({kk_sums[g].mbar:.0f} mbar)')
    ax.hist(Iv[np.isfinite(Iv)], ec.I_EDGES, histtype='step', color='grey', label=f'{v} (0 mbar)')
    ax.axvspan(*kk_win[g], color='C1', alpha=0.2, lw=0)
    ax.set(xscale='log', xlim=(np.nanpercentile(np.r_[Ig, Iv], 0.5) / 2, np.nanpercentile(np.r_[Ig, Iv], 99.5) * 2),
           title=f'used: {ng} / {nv} shots', xlabel='reference intensity per shot (counts)')
    ax.legend(fontsize=7)
axs[0, 0].set_ylabel('shots')
fig.suptitle('intensity window (orange); rows: '
             + ', '.join(f'{k} {r.start}:{r.stop}' for k, r in KK_SETUP['regions'].items()), fontsize=10)
plt.show()

print('---- plan')
jobs, left = an.todo()
from collections import Counter
print('jobs', len(jobs), 'left', len(left), Counter((j['prio'], j['kind']) for j in left))
for j in left[:12]: print(j['prio'], j['kind'], j['run'], j['args'], (j['file'] or '')[-60:])
print('ready', an.ready_runs())
print('ok')
