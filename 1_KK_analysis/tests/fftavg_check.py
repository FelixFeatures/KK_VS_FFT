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
    _n[0]+=1; plt.gcf().savefig(f'{P}/db/plots/fftavg_check_{_n[0]}.png', dpi=55); plt.close('all'); print(f'[plot {_n[0]}, {time.time()-_t0:.0f} s]', flush=True)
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
    signal=slice(1100, 1360),      # signal lobe: through the gas
    between=slice(1360, 1460),     # gap between the lobes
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
# ec.plot_run(RUNS, SETUP_RUNS, CAL, vmin=VMIN_A, vmax=VMAX_A, recompute=RECOMPUTE_A)  # mean over the runs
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



# ---- fft2fn
print("---- fft2fn", flush=True)
import dask


def _abs_sum(block, win, s, sub_mean):
    """Worker: sum over the shots of a chunk of |FFT2((shot [- mean]) x Hann)| (numpy only)."""
    b = np.nan_to_num(np.asarray(block, 'float32'))
    if sub_mean:
        b = b - (b * win).sum((1, 2), keepdims=True) / win.sum()
    return np.abs(np.fft.fft2(b * win, s=s)).sum(0)[None]


def hann_fft2(da, FRAMES=None, SUBTRACT_MEAN=False, PAD_POW2=True, AVERAGE='incoherent'):
    """Hann-windowed 2D FFT of single shots (or means) of a (train_id, marana_dim_1, marana_dim_2) DataArray.

    FRAMES:        int (one shot), slice (these shots), None (all shots), or a list (one row each).
    AVERAGE:       for slice / None: 'incoherent' = mean(|FFT|) over the single shots (fringes that move from shot
                   to shot stay visible); 'coherent' = |mean(FFT)| = |FFT of the mean frame| (noise averages down).
    SUBTRACT_MEAN: subtract the window-weighted mean before windowing (removes the big peak at frequency 0).
    PAD_POW2:      zero-pad each axis to the next power of 2 (finer frequency grid; no new information).

    Returns dict:
      shot     (frame, dim_1, dim_2)   the frames as selected (NaN -> 0)
      windowed (frame, dim_1, dim_2)   (frame - mean) * Hann window
      power    (frame, freq_1, freq_2) squared amplitude: mean(|FFT|)^2 (incoherent) or |mean(FFT)|^2 (coherent),
               frequency 0 in the centre; frequencies in cycles per unit of the
               axis: cycles / px, or cycles / eV if the energy axis is photon_energy (ec.to_uniform)
      titles   one title per frame
    """
    import xarray as xr
    d1, d2 = da.dims[-2:]
    sel = list(FRAMES) if isinstance(FRAMES, (list, tuple)) else [FRAMES]

    n1, n2 = da.sizes[d1], da.sizes[d2]
    m1, m2 = (int(2 ** np.ceil(np.log2(n))) for n in (n1, n2)) if PAD_POW2 else (n1, n2)
    win = np.outer(np.hanning(n1), np.hanning(n2)).astype('float32')

    def window(a):                                                     # (frame - mean) x Hann
        if SUBTRACT_MEAN:
            a = a - (a * win).sum((-2, -1), keepdims=True) / win.sum()
        return a * win

    imgs, wins, powers, titles = [], [], [], []
    for f in sel:
        if 'train_id' not in da.dims or isinstance(f, (int, np.integer)):    # one frame: plain FFT
            img = da if 'train_id' not in da.dims else da.isel(train_id=int(f))
            t = '2D frame' if 'train_id' not in da.dims else f'shot {int(f)} (train_id {int(img.train_id)})'
            a = np.nan_to_num(img.astype('float32').compute().values)
            P = np.abs(np.fft.fft2(window(a), s=(m1, m2))) ** 2
        else:
            sub = da if f is None else da.isel(train_id=f)
            ns = sub.sizes['train_id']
            mean_ = sub.astype('float32').mean('train_id')
            if AVERAGE == 'incoherent':                                # FFT per shot, mean(|FFT|)
                x = sub.astype('float32').data.rechunk({1: -1, 2: -1})
                asum = x.map_blocks(_abs_sum, win, (m1, m2), SUBTRACT_MEAN, dtype='float64',
                                    chunks=((1,) * x.numblocks[0], (m1,), (m2,))).sum(0)
                a, A = dask.compute(mean_.data, asum)
                a = np.nan_to_num(np.asarray(a)); P = (A / ns) ** 2
                t = f'incoherent: mean(|FFT|) of {ns} shots'
            else:                                                      # mean(FFT) = FFT of the mean frame
                a = np.nan_to_num(mean_.compute().values)
                P = np.abs(np.fft.fft2(window(a), s=(m1, m2))) ** 2
                t = f'coherent: |mean(FFT)| of {ns} shots'
        imgs.append(a); wins.append(window(a)); powers.append(np.fft.fftshift(P))
        titles.append(t)
    shot, windowed = np.stack(imgs), np.stack(wins)
    power = np.stack(powers).astype('float32')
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
                           attrs={'pad': (m1, m2), 'roi_shape': (n1, n2), 'step': (dx1, dx2), 'average': AVERAGE,
                                  'unit': (d1, 'eV' if d2 == 'photon_energy' else 'px'),
                                  # pixel axis with a calibration: mean |dE/dpx| (eV/px) for an approximate time axis
                                  'eV_per_px': (float(np.abs(np.median(np.diff(da['photon_energy'].values))))
                                                if d2 != 'photon_energy' and 'photon_energy' in da.coords
                                                and da['photon_energy'].dims == (d2,) else None)}),
        titles=titles)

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

FFT_RUNS=[58402, 58405]; FFT_REGION=REGION; FFT_UNIFORM_E=False; FY_BAND=(0.10, 0.26); fft_res={}
# ---- fpa_bp
print("---- fpa_bp", flush=True)
# band-pass + inverse FFT per single shot -> complex fringe signal c(y, E): phase and amplitude per run
# uses FFT_RUNS, FFT_REGION, FFT_UNIFORM_E, FY_BAND and the sideband found in fft_res (cell above)
import xarray as xr

PH_FRAMES = None             # shots used: None = all, or a slice, e.g. slice(0, 2000)
PH_AVERAGE = 'coherent'        # 'piston': per shot the common phase removed, then averaged (robust against fringe
                             # jitter); 'coherent': plain mean of c (= c of the mean frame)
EDGE_ROWS = 5                # rows at the top and bottom not used (circular FFT + band filter mix the two edges)
MASK_FRAC = 0.05             # phase shown where |c| > MASK_FRAC x max |c|


def band_filter(n1, n2, dx1, band):
    """Hann window across `band` (lo, hi) of the positive frequencies along dim_1 (cycles/unit), all
    frequencies along dim_2 kept; unshifted FFT order, shape (n1, n2)."""
    f1 = np.fft.fftfreq(n1, d=dx1)
    lo, hi = band
    w = np.where((f1 >= lo) & (f1 <= hi), 0.5 * (1 - np.cos(2 * np.pi * (f1 - lo) / (hi - lo))), 0.0)
    return np.repeat(w[:, None], n2, axis=1)


def _bp_block(block, win, H, demod):
    """Worker: one chunk of shots -> sum |FFT x H| (cut spectrum, incoherent), sum c, sum of c with the
    per-shot common phase removed; c = iFFT(FFT(shot x Hann) x H) x demodulation (numpy only)."""
    b = np.nan_to_num(np.asarray(block, 'float32'))
    A = np.zeros(b.shape[1:]); Cc = np.zeros(b.shape[1:], complex); Cp = np.zeros(b.shape[1:], complex)
    for k in range(0, len(b), 32):                                     # 32 shots at a time (memory)
        FH = np.fft.fft2(b[k:k + 32] * win) * H
        c = np.fft.ifft2(FH) * demod
        S = c.sum((1, 2))                                              # common phase of each shot
        rot = np.conj(S) / np.maximum(np.abs(S), 1e-30)
        A += np.abs(FH).sum(0); Cc += c.sum(0); Cp += (c * rot[:, None, None]).sum(0)
    return A, Cc, Cp, len(b)


def sideband_peak(power, band):
    """(f1, f2) of the maximum of a hann_fft2 power map inside the band (positive f1), refined by the
    centroid of the 3 x 3 neighbourhood."""
    P = power.sel(freq_1=slice(band[0], band[1]))
    i, j = np.unravel_index(int(np.nanargmax(P.values)), P.shape)
    sl1, sl2 = slice(max(i - 1, 0), i + 2), slice(max(j - 1, 0), j + 2)
    w = P.values[sl1, sl2]
    f1 = (w.sum(1) * P.freq_1.values[sl1]).sum() / w.sum()
    f2 = (w.sum(0) * P.freq_2.values[sl2]).sum() / w.sum()
    return float(f1), float(f2)


ph_res = {}
for r in FFT_RUNS:
    da = sig_rois[r] if FFT_REGION == REGION else region_da(ds_runs[r], FFT_REGION)
    if FFT_UNIFORM_E:
        da = ec.to_uniform(da.drop_vars('wavelength_nm', errors='ignore'), CAL)
    if PH_FRAMES is not None:
        da = da.isel(train_id=PH_FRAMES)
    d1, d2 = da.dims[-2:]
    n1, n2 = da.sizes[d1], da.sizes[d2]
    dx1 = float(np.median(np.diff(da[d1].values))); dx2 = float(np.median(np.diff(da[d2].values)))
    if r not in fft_res:                                               # sideband from the mean frame
        fft_res[r] = hann_fft2(da, [None], PAD_POW2=False, AVERAGE='coherent')
    f1, f2 = sideband_peak(fft_res[r]['power'].isel(frame=0), FY_BAND)
    win = np.outer(np.hanning(n1), np.hanning(n2)).astype('float32')
    H = band_filter(n1, n2, dx1, FY_BAND)
    y = np.arange(n1)[:, None] * dx1; x = np.arange(n2)[None, :] * dx2
    demod = np.exp(-2j * np.pi * (f1 * y + f2 * x))                    # sideband -> frequency 0 (carrier + ramp)

    x_ = da.astype('float32').data.rechunk({1: -1, 2: -1})
    parts = dask.compute(*[dask.delayed(_bp_block)(b, win, H, demod) for b in x_.to_delayed().ravel()])
    ns = sum(p[3] for p in parts)
    A = sum(p[0] for p in parts) / ns
    C = sum(p[2 if PH_AVERAGE == 'piston' else 1] for p in parts) / ns

    coords = {d1: da[d1].values, d2: da[d2].values}
    if 'photon_energy' in da.coords and d2 != 'photon_energy':
        coords['photon_energy'] = (d2, da['photon_energy'].values)
    Cda = xr.DataArray(C, dims=(d1, d2), coords=coords)
    ok = np.abs(C) > MASK_FRAC * np.abs(C).max()
    ok[:EDGE_ROWS] = False; ok[n1 - EDGE_ROWS:] = False
    pool = np.where(ok, C, 0).sum(0)                                   # rows summed (complex): weighted by |c|
    ph_res[r] = dict(c=Cda, valid=xr.DataArray(ok, dims=(d1, d2), coords=coords),
                     cut=np.fft.fftshift(A), f1=np.fft.fftshift(np.fft.fftfreq(n1, dx1)),
                     f2=np.fft.fftshift(np.fft.fftfreq(n2, dx2)), sideband=(f1, f2), n_shots=ns, pool=pool,
                     average=PH_AVERAGE, band=FY_BAND)
    print(f'run {r}: {ns} shots, sideband at {f1:.4f} cycles/{d1}, {f2:+.4f} cycles/{d2.split("_")[0]}')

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
    ax[0].set(xlabel=f'frequency along {d2} (cycles/{"eV" if d2 == "photon_energy" else "px"})',
              ylabel=f'frequency along {d1} (cycles/px)', title=f'run {r}: cut |FFT| ({d["n_shots"]} single shots)')
    # 2) phase map, 3) amplitude map
    im = xr.apply_ufunc(np.angle, C).where(ok).plot.imshow(ax=ax[1], cmap='twilight', vmin=-np.pi, vmax=np.pi,
                                                add_colorbar=False)
    fig.colorbar(im, ax=ax[1], label='phase (rad)')
    im = np.abs(C).plot.imshow(ax=ax[2], cmap='viridis', add_colorbar=False)
    fig.colorbar(im, ax=ax[2], label='|c| (counts)')
    ax[1].set_title(f'phase of c ({d["average"]} mean)'); ax[2].set_title('amplitude |c|')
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
    tw.plot(xE, np.where(use, np.angle(d['pool']), np.nan), color='C4', lw=1)
    tw.set_ylabel('phase (rad)', color='C4'); tw.set_ylim(-np.pi, np.pi)
    px_top(ax[3])
plt.show()
print('ok')
