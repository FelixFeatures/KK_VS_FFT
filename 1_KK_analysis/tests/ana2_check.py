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

CMAP = 'nipy_spectral'
HC = 1239.84198        # eV nm
import time; _t0=time.time()
_n=[0]
def _save():
    _n[0]+=1; plt.gcf().savefig(f'{P}/db/plots/ana2_check_{_n[0]}.png', dpi=55); plt.close('all'); print(f'[plot {_n[0]}, {time.time()-_t0:.0f} s]', flush=True)
plt.show=_save

# ---- c98e5cde
print("---- c98e5cde", flush=True)
import importlib
import energy_cal as ec
importlib.reload(marana); importlib.reload(ec)       # the package versions on jhub

SETTINGS = 'plan1'           # saved calibration settings (ec.available())
PAIRS = [                    # (gas run, 0 mbar run) for the whole analysis: Sunday, 24.4 eV nominal, filter F5
    (58403, 58405),          # 10 mbar
    (58400, 58405),          # 25 mbar
    (58401, 58405),          # 50 mbar
    (58402, 58405),          # 100 mbar
]
WITH_VAC = True              # the 0 mbar runs also in the shot plots and the FFT below
ROI_A = dict(marana_dim_1=slice(1100, 1750), marana_dim_2=slice(650, 1200))   # one ROI for all runs; None: saved;
                             # marana_dim_2 also as energy=(e_lo, e_hi) in eV
REGIONS_A = dict(            # one set of regions for all runs, rows along marana_dim_1 (rotated); None: saved
    signal=slice(1100, 1400),      # signal lobe: through the gas
    between=slice(1400, 1460),     # gap between the lobes
    reference=slice(1460, 1750),   # reference lobe: past the gas
)
DARK_A = None                # None: saved dark; or a run number
REGION = 'between'           # region for the shot plots and the FFT: 'signal', 'between' or 'reference'
VMIN_A, VMAX_A = None, 200   # colour limits of the overview plot (counts); None: 1st / 99.5th percentile
RECOMPUTE_A = False          # True: mean frames + per-train values read anew (caches overwritten)

RUNS = list(dict.fromkeys(r for g, v in PAIRS for r in ((g, v) if WITH_VAC else (g,))))
ec.describe(SETTINGS)
SETUP_A, CAL = ec.load_setup(SETTINGS)
SETUP_RUNS = ec.make_setup(SETUP_A['angle'], DARK_A or SETUP_A['dark'],              # the one setup of the analysis
                           ec._roi_px(ROI_A, CAL) if ROI_A else SETUP_A['roi'],
                           REGIONS_A or SETUP_A['regions'], name=SETTINGS)
ds_runs = {r: ec.load_run(r, SETUP_RUNS, CAL, recompute=RECOMPUTE_A) for r in RUNS}  # lazy
ec.plot_run(RUNS, SETUP_RUNS, CAL, vmin=VMIN_A, vmax=VMAX_A, recompute=RECOMPUTE_A)  # mean over the runs
plt.show()


def region_da(ds, name):
    """One region of a load_run Dataset as (train_id, marana_dim_1, marana_dim_2), with photon_energy and the
    per-train coords; attrs run, bg, region, settings."""
    da = ds[name].rename({f'marana_dim_1_{name}': 'marana_dim_1'})
    da.attrs.update(run=ds.attrs['run'], bg=ds.attrs['dark'], region=name, settings=ds.attrs.get('settings', ''))
    return da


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
SHOTS = [124]                # per run, one panel each: int = single shot (position, -1 = last), slice = mean over
                             # those shots, None = mean over all shots; e.g. [None, 124, slice(0, 500)]
VMIN_S, VMAX_S = None, None  # colour limits (counts), shared by the panels of a run; None: 5th / 95th percentile

for r, da in sig_rois.items():                       # one figure per run, region REGION
    _ = show_2D(da, SHOTS, cmap='viridis', vmin=VMIN_S, vmax=VMAX_S)
    plt.show()

# ---- fft2fn
print("---- fft2fn", flush=True)
def hann_fft2(da, FRAMES=0, SUBTRACT_MEAN=False, PAD_POW2=True):
    """Hann-windowed 2D FFT of single shots (or means) of a (train_id, marana_dim_1, marana_dim_2) DataArray.

    FRAMES:        as in show_2D: int (one shot), slice (mean over these shots), None (mean over all), or a list.
    SUBTRACT_MEAN: subtract the window-weighted mean before windowing (removes the big peak at frequency 0).
    PAD_POW2:      zero-pad each axis to the next power of 2 (finer frequency grid; no new information).

    Returns dict:
      shot     (frame, dim_1, dim_2)   the frames as selected (NaN -> 0)
      windowed (frame, dim_1, dim_2)   (frame - mean) * Hann window
      power    (frame, freq_1, freq_2) |FFT|^2, frequency 0 in the centre; frequencies in cycles per unit of the
               axis: cycles / px, or cycles / eV if the energy axis is photon_energy (ec.to_uniform)
      titles   one title per frame
    """
    import xarray as xr
    d1, d2 = da.dims[-2:]
    sel = list(FRAMES) if isinstance(FRAMES, (list, tuple)) else [FRAMES]

    # 1) the frames (same selection as show_2D)
    imgs, titles = [], []
    for f in sel:
        if 'train_id' not in da.dims:
            img, t = da, '2D frame'
        elif isinstance(f, (int, np.integer)):
            img = da.isel(train_id=int(f))
            t = f'shot {int(f)} (train_id {int(img.train_id)})'
        else:
            sub = da if f is None else da.isel(train_id=f)
            img = sub.mean('train_id')
            t = f'mean over {sub.sizes["train_id"]} shots'
        a = img.astype('float32').compute().values
        if np.isnan(a).any():
            t += f'  ({int(np.isnan(a).sum())} NaN px -> 0)'
        imgs.append(np.nan_to_num(a))
        titles.append(t)
    shot = np.stack(imgs)
    n1, n2 = shot.shape[-2:]

    # 2) + 3) mean removed, Hann window
    win = np.outer(np.hanning(n1), np.hanning(n2)).astype('float32')
    if SUBTRACT_MEAN:
        mean = (shot * win).sum((1, 2), keepdims=True) / win.sum()   # window-weighted mean per frame
        windowed = (shot - mean) * win
    else:
        windowed = shot * win

    # 4) + 5) zero padding, 2D FFT, frequency 0 in the centre
    m1, m2 = (int(2 ** np.ceil(np.log2(n))) for n in (n1, n2)) if PAD_POW2 else (n1, n2)
    F = np.fft.fftshift(np.fft.fft2(windowed, s=(m1, m2)), axes=(1, 2))
    power = (np.abs(F) ** 2).astype('float32')
    step = lambda d: float(np.median(np.diff(da[d].values))) if da.sizes[d] > 1 else 1.0
    dx1, dx2 = step(d1), step(d2)                                    # 1 px, or dE (eV) on a uniform energy grid
    f1 = np.fft.fftshift(np.fft.fftfreq(m1, d=dx1))                  # cycles / unit along dim_1
    f2 = np.fft.fftshift(np.fft.fftfreq(m2, d=dx2))                  # cycles / unit along dim_2

    frame = np.arange(len(sel))
    xy = {'frame': frame, d1: da[d1].values, d2: da[d2].values}
    if d2 != 'photon_energy' and 'photon_energy' in da.coords and da['photon_energy'].dims == (d2,):
        xy['photon_energy'] = (d2, da['photon_energy'].values)
    return dict(
        shot=xr.DataArray(shot, dims=('frame', d1, d2), coords=xy),
        windowed=xr.DataArray(windowed, dims=('frame', d1, d2), coords=xy),
        power=xr.DataArray(power, dims=('frame', 'freq_1', 'freq_2'),
                           coords={'frame': frame, 'freq_1': f1, 'freq_2': f2},
                           attrs={'pad': (m1, m2), 'roi_shape': (n1, n2), 'step': (dx1, dx2),
                                  'unit': (d1, 'eV' if d2 == 'photon_energy' else 'px'),
                                  # pixel axis with a calibration: mean |dE/dpx| (eV/px) for an approximate time axis
                                  'eV_per_px': (float(np.abs(np.median(np.diff(da['photon_energy'].values))))
                                                if d2 != 'photon_energy' and 'photon_energy' in da.coords
                                                and da['photon_energy'].dims == (d2,) else None)}),
        titles=titles)

# ---- fft2show
print("---- fft2show", flush=True)
def show_hann_fft2(res, FMAX=0.5, cmap=None, suptitle=''):
    """Plot the result of hann_fft2: one row per frame, columns shot | shot x Hann | log10 |FFT|^2.
    One colorbar per column (shared by all rows). FMAX: zoom of the FFT panel to |frequency| <= FMAX x Nyquist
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
            (win, '(shot - mean) x Hann', np.nanpercentile(win, [0.5, 99.5]), 'counts'),
            (zoom, 'log10 |FFT|^2', np.nanpercentile(zoom, [50, 99.99]), 'log10 power')]
    fig, axs = plt.subplots(n, 3, figsize=(17, 4.6 * n), squeeze=False, layout='constrained')
    for c, (data, name, (lo, hi), label) in enumerate(cols):
        for r in range(n):
            im = data.isel(frame=r).plot.imshow(ax=axs[r, c], cmap=cmap, vmin=lo, vmax=hi, add_colorbar=False)
            axs[r, c].set_title(f'{name}\n{res["titles"][r]}', fontsize=9)
            if c == 2:
                ax_ = axs[r, c]
                ax_.set(ylabel=f'frequency along {d1} (cycles/px)')
                ax_.axhline(0, color='w', lw=0.4, alpha=0.5); ax_.axvline(0, color='w', lw=0.4, alpha=0.5)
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
FFT_RUNS = RUNS[:2]              # runs to transform (one figure each), e.g. [58402]
FFT_REGION = REGION          # region for the FFT: 'signal', 'between', 'reference' (REGION: the one loaded above)
FFT_FRAMES = [
        # 132,            # single shot
        # 2000,           # single shot
        slice(100, 300)   # avg before fft over slice
]
FFT_ZOOM = 1.0               # show |frequency| <= FFT_ZOOM x Nyquist on both axes (1: full range)
FFT_UNIFORM_E = False        # True: energy axis resampled to a uniform photon-energy grid first (ec.to_uniform):
                             # frequency in cycles / eV <-> time; damps fringes near the pixel Nyquist (period < ~5 px)

fft_res = {}
for r in FFT_RUNS:
    fft_da = sig_rois[r] if FFT_REGION == REGION else region_da(ds_runs[r], FFT_REGION)
    if FFT_UNIFORM_E:
        fft_da = ec.to_uniform(fft_da.drop_vars('wavelength_nm', errors='ignore'), CAL)
    fft_res[r] = hann_fft2(fft_da, FFT_FRAMES, SUBTRACT_MEAN=False, PAD_POW2=False)
    fft_res[r]['shot'].attrs.update(run=r, region=FFT_REGION)
    _ = show_hann_fft2(fft_res[r], FMAX=FFT_ZOOM)
    plt.show()

# ---- kk_sel
print("---- kk_sel", flush=True)
importlib.reload(marana); importlib.reload(ec)

KK_PAIRS = PAIRS             # from the loading cell; or a sub-list, e.g. [(58402, 58405)]
KK_REGIONS = None            # None: the regions of the loading cell; or dict(signal=, between=, reference=)
I_RANGE = None               # reference intensity per shot (counts), (lo, hi), snapped to the bins; None: per pair the
                             # range both runs cover (10..90 % of each)
N_BLOCKS = 4                 # shot blocks per run, for the error band
RECOMPUTE_KK = False         # True: read the runs again (cache overwritten)

KK_SETUP = SETUP_RUNS if KK_REGIONS is None else dict(SETUP_RUNS, regions=marana.check_regions(KK_REGIONS,
                                                                                               SETUP_RUNS['roi']))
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

# ---- kk_od
print("---- kk_od", flush=True)
from scipy.signal import hilbert

KK_OD_REGIONS = [
    # 'signal', 
    'between', 
    # 'reference'
    ]   # regions whose rows get OD -> KK

NORM_REF = False             # True: also divide by the reference region summed over its rows (SASE spectrum per energy)
LIT_FRAC = 0.15              # energy columns used: 0 mbar reference spectrum > LIT_FRAC x its max (one connected range)
ROW_FRAC = 0.1               # rows used: 0 mbar intensity of the row > ROW_FRAC x the median row of the region
EDGE = 10                    # points at each end of the lit range that set the OD baseline (KK assumes OD = 0 outside)
PAD = 8                      # zero padding of the Hilbert transform (x length)
PHASE_LIM = None             # colour range of the phase maps +-PHASE_LIM (rad); None: the largest |phase| of the run


def kk_phase(od, edge=EDGE, pad=PAD):
    """phi(E) = -1/2 H[OD](E) along the last axis; OD on a uniform, increasing energy grid, no NaN.
    The transform assumes OD = 0 outside the window: the straight line through the mean OD of the first and last
    `edge` points is subtracted first (offset / slope of the arm transfer, not absorption), then zero padded.
    Sign: phi > 0 below an absorption line (n - 1 > 0 there)."""
    od = np.asarray(od, float)
    n = od.shape[-1]
    a = od[..., :edge].mean(-1, keepdims=True); b = od[..., -edge:].mean(-1, keepdims=True)
    x = (np.arange(n) - (edge - 1) / 2) / (n - edge)
    y = od - (a + (b - a) * x)
    m = pad * n; s0 = (m - n) // 2
    z = np.zeros(od.shape[:-1] + (m,)); z[..., s0:s0 + n] = y
    return -0.5 * np.imag(hilbert(z, axis=-1))[..., s0:s0 + n], y


def to_grid(px, val, grid):
    """Values on pixels (last axis) -> uniform energy grid, NaN gaps interpolated (rows without data stay NaN)."""
    e = ec.energy(CAL, px)
    o = np.argsort(e)
    out = np.full(val.shape[:-1] + (len(grid),), np.nan)
    for i in np.ndindex(val.shape[:-1]):
        ok = np.isfinite(val[i][o])
        if ok.sum() > 2:
            out[i] = np.interp(grid, e[o][ok], val[i][o][ok])
    return out


def od_parts(g, v, region, rows_ok, lit, blocks=None):
    """OD(y, px) per row of ``region`` and pooled over its rows_ok for one pair, on the lit columns: mean per shot
    of the gas run / mean per shot of the 0 mbar run (NORM_REF: each also divided by the reference region sum)."""
    Sg, ng = ec.select_sums(kk_sums[g], kk_win[g], blocks); Sv, nv = ec.select_sums(kk_sums[v], kk_win[g], blocks)
    rs, rr = KK_SETUP['regions'][region], KK_SETUP['regions']['reference']
    sig = lambda S: S.sel(marana_dim_1=slice(rs.start, rs.stop - 1)).values
    ref = lambda S: S.sel(marana_dim_1=slice(rr.start, rr.stop - 1)).values.sum(0)
    Ng, Nv = (ref(Sg), ref(Sv)) if NORM_REF else (ng, nv)            # normalisation: reference sum or shot number
    with np.errstate(divide='ignore', invalid='ignore'):
        od = -np.log((sig(Sg) / Ng) / (sig(Sv) / Nv))
        pool = -np.log((sig(Sg)[rows_ok].sum(0) / Ng) / (sig(Sv)[rows_ok].sum(0) / Nv))
    return od[:, lit], pool[lit], ng, nv


kk = {}
for g, v in KK_PAIRS:
    Sv = ec.select_sums(kk_sums[v], kk_win[g])[0]
    rr = KK_SETUP['regions']['reference']
    Rv = Sv.sel(marana_dim_1=slice(rr.start, rr.stop - 1)).values.sum(0)
    on = Rv > LIT_FRAC * Rv.max()                                    # longest connected lit range (same for all regions)
    lab = np.cumsum(np.r_[True, on[1:] != on[:-1]]); best = np.bincount(lab[on]).argmax()
    lit = on & (lab == best)
    px = Sv.marana_dim_2.values[lit]
    e = ec.energy(CAL, px)
    grid = np.arange(e.min(), e.max(), np.abs(np.diff(e)).min())
    for region in KK_OD_REGIONS:
        rs = KK_SETUP['regions'][region]
        rowI = Sv.sel(marana_dim_1=slice(rs.start, rs.stop - 1)).values[:, lit].sum(1)
        rows_ok = rowI > ROW_FRAC * np.median(rowI)
        rows = Sv.marana_dim_1.sel(marana_dim_1=slice(rs.start, rs.stop - 1)).values

        od, pool, ng, nv = od_parts(g, v, region, rows_ok, lit)
        od[~rows_ok] = np.nan
        OD = to_grid(px, od, grid); ODp = to_grid(px, pool, grid)
        PH = np.full_like(OD, np.nan); ok = np.isfinite(OD).all(1)
        PH[ok], _ = kk_phase(OD[ok]); PHp, _ = kk_phase(ODp)
        blk = np.array([kk_phase(to_grid(px, od_parts(g, v, region, rows_ok, lit, [b])[1], grid))[0]
                        for b in range(N_BLOCKS)])
        kk[g, region] = dict(vac=v, mbar=kk_sums[g].mbar, E=grid, rows=rows, OD=OD, phi=PH, OD_pool=ODp, phi_pool=PHp,
                             phi_err=np.nanstd(blk, 0) / np.sqrt(N_BLOCKS), n_shots=(ng, nv), window=kk_win[g])

KK_COLORS = dict(signal='tab:orange', between='grey', reference='tab:cyan')
line = ec.HE_LINES.get('1s3p')
pairs = list(dict.fromkeys(g for g, _ in kk))
fig, axs = plt.subplots(len(pairs), 4, figsize=(19, 3.6 * len(pairs)), squeeze=False, layout='constrained',
                        sharex=True)
for g, ax in zip(pairs, axs):
    regs = [(r, kk[g, r]) for r in KK_OD_REGIONS]
    E, d0 = regs[0][1]['E'], regs[0][1]
    r0 = min(d['rows'][0] for _, d in regs); r1 = max(d['rows'][-1] for _, d in regs)
    ODm = np.full((r1 - r0 + 1, len(E)), np.nan); PHm = ODm.copy()       # all regions in one map (rows in between: NaN)
    for _, d in regs:
        ODm[d['rows'] - r0] = d['OD']; PHm[d['rows'] - r0] = d['phi']
    ext = [E[0], E[-1], r0 - 0.5, r1 + 0.5]
    lo, hi = np.nanpercentile(ODm, [1, 99])
    plim = PHASE_LIM or 1.05 * np.nanmax(np.abs(PHm))
    fig.colorbar(ax[0].imshow(ODm, origin='lower', aspect='auto', extent=ext, cmap='RdBu', vmin=lo, vmax=hi),
                 ax=ax[0], label='OD')
    fig.colorbar(ax[1].imshow(PHm, origin='lower', aspect='auto', extent=ext, cmap='twilight_shifted',
                              vmin=-plim, vmax=plim), ax=ax[1], label='phase KK (rad)')
    for r, d in regs:
        s, c = KK_SETUP['regions'][r], KK_COLORS.get(r, 'k')
        for a in ax[:2]:                                               # region borders + name
            a.axhline(s.start - 0.5, color=c, lw=1.2); a.axhline(s.stop - 0.5, color=c, lw=1.2)
            a.text(E[0], s.stop - 0.5, f' {r}', color=c, va='top', fontsize=8)
        ax[2].plot(E, d['OD_pool'], color=c, label=r)
        ax[3].fill_between(E, d['phi_pool'] - d['phi_err'], d['phi_pool'] + d['phi_err'], color=c, alpha=0.3, lw=0)
        ax[3].plot(E, d['phi_pool'], color=c, label=r)
    ax[0].set(ylabel='marana_dim_1 (px)', title=f'{g} ({d0["mbar"]:.0f} mbar) / {d0["vac"]}: OD per row')
    ax[1].set(title='phase KK per row')
    ax[2].set(ylabel='OD', title='OD, rows pooled per region')
    ax[3].set(ylabel='phase KK (rad)',
              title=f'phase KK, rows pooled ({d0["n_shots"][0]} / {d0["n_shots"][1]} shots)')
    ax[3].axhline(0, color='grey', lw=0.5); ax[3].legend(fontsize=8)
    for a in ax:
        if line:
            a.axvline(line, color='r', ls=':', lw=0.8)
for a in axs[0]:
    px_top(a)                                                          # pixels on top of the first row
for a in axs[-1]:
    a.set_xlabel('photon energy (eV)')
plt.show()

print('ok')
