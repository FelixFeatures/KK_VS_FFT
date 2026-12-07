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
    _n[0]+=1; plt.gcf().savefig(f'{P}/db/plots/shots_check_{_n[0]}.png', dpi=55); plt.close('all'); print(f'[plot {_n[0]}, {time.time()-_t0:.0f} s]', flush=True)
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

# ---- shots first
print("---- shots first", flush=True)
import pathlib
import xarray as xr

SHOTS = [124]                # one column each: int = single shot (position, -1 = last), slice = mean over those
                             # shots, None = mean over all shots; e.g. [None, 124, slice(0, 500)]
VMIN_S, VMAX_S = None, None  # colour limits (counts), shared by all panels; None: 5th / 95th percentile of all
RECOMPUTE_S = False          # True: compute the images anew (cache overwritten)
SHOT_CACHE = pathlib.Path(P) / 'db' / 'shot_frames'   # one file per (run, region rows, ROI, angle, dark, shot)


def shot_image(r, da, f):
    """2D image of run r (DataArray of one region) for one SHOTS entry, cached on disk; key = run, rows,
    columns, angle, dark and the shot selection. Returns (image DataArray with photon_energy, title)."""
    s = SETUP_RUNS
    spec = ('all' if f is None else f'shot{int(f)}' if isinstance(f, (int, np.integer))
            else f's{f.start}-{f.stop}-{f.step}')
    key = (f'{r}_d1-{int(da.marana_dim_1[0])}-{int(da.marana_dim_1[-1])}_d2-{int(da.marana_dim_2[0])}-'
           f'{int(da.marana_dim_2[-1])}_a{s["angle"]:.4f}_dark{s["dark"]}_{spec}.npz')
    file = SHOT_CACHE / key
    if file.exists() and not RECOMPUTE_S:
        z = np.load(file)
        img, title = z['img'], str(z['title'])
    else:
        if f is None or isinstance(f, slice):                       # mean over shots (reads them once)
            sub = da if f is None else da.isel(train_id=f)
            img = sub.astype('float32').mean('train_id').compute().values
            title = f'mean of {sub.sizes["train_id"]} shots'
        else:
            one = da.isel(train_id=int(f))
            img = one.astype('float32').compute().values
            title = f'shot {int(f)} (train_id {int(one.train_id)})'
        SHOT_CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(file, img=img, title=title)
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

# ---- shots cached
print("---- shots cached", flush=True)
import pathlib
import xarray as xr

SHOTS = [124]                # one column each: int = single shot (position, -1 = last), slice = mean over those
                             # shots, None = mean over all shots; e.g. [None, 124, slice(0, 500)]
VMIN_S, VMAX_S = None, None  # colour limits (counts), shared by all panels; None: 5th / 95th percentile of all
RECOMPUTE_S = False          # True: compute the images anew (cache overwritten)
SHOT_CACHE = pathlib.Path(P) / 'db' / 'shot_frames'   # one file per (run, region rows, ROI, angle, dark, shot)


def shot_image(r, da, f):
    """2D image of run r (DataArray of one region) for one SHOTS entry, cached on disk; key = run, rows,
    columns, angle, dark and the shot selection. Returns (image DataArray with photon_energy, title)."""
    s = SETUP_RUNS
    spec = ('all' if f is None else f'shot{int(f)}' if isinstance(f, (int, np.integer))
            else f's{f.start}-{f.stop}-{f.step}')
    key = (f'{r}_d1-{int(da.marana_dim_1[0])}-{int(da.marana_dim_1[-1])}_d2-{int(da.marana_dim_2[0])}-'
           f'{int(da.marana_dim_2[-1])}_a{s["angle"]:.4f}_dark{s["dark"]}_{spec}.npz')
    file = SHOT_CACHE / key
    if file.exists() and not RECOMPUTE_S:
        z = np.load(file)
        img, title = z['img'], str(z['title'])
    else:
        if f is None or isinstance(f, slice):                       # mean over shots (reads them once)
            sub = da if f is None else da.isel(train_id=f)
            img = sub.astype('float32').mean('train_id').compute().values
            title = f'mean of {sub.sizes["train_id"]} shots'
        else:
            one = da.isel(train_id=int(f))
            img = one.astype('float32').compute().values
            title = f'shot {int(f)} (train_id {int(one.train_id)})'
        SHOT_CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(file, img=img, title=title)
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

# ---- shots 3
print("---- shots 3", flush=True)
import pathlib
import xarray as xr

SHOTS = [124, None]                # one column each: int = single shot (position, -1 = last), slice = mean over those
                             # shots, None = mean over all shots; e.g. [None, 124, slice(0, 500)]
VMIN_S, VMAX_S = None, None  # colour limits (counts), shared by all panels; None: 5th / 95th percentile of all
RECOMPUTE_S = False          # True: compute the images anew (cache overwritten)
SHOT_CACHE = pathlib.Path(P) / 'db' / 'shot_frames'   # one file per (run, region rows, ROI, angle, dark, shot)


def shot_image(r, da, f):
    """2D image of run r (DataArray of one region) for one SHOTS entry, cached on disk; key = run, rows,
    columns, angle, dark and the shot selection. Returns (image DataArray with photon_energy, title)."""
    s = SETUP_RUNS
    spec = ('all' if f is None else f'shot{int(f)}' if isinstance(f, (int, np.integer))
            else f's{f.start}-{f.stop}-{f.step}')
    key = (f'{r}_d1-{int(da.marana_dim_1[0])}-{int(da.marana_dim_1[-1])}_d2-{int(da.marana_dim_2[0])}-'
           f'{int(da.marana_dim_2[-1])}_a{s["angle"]:.4f}_dark{s["dark"]}_{spec}.npz')
    file = SHOT_CACHE / key
    if file.exists() and not RECOMPUTE_S:
        z = np.load(file)
        img, title = z['img'], str(z['title'])
    else:
        if f is None or isinstance(f, slice):                       # mean over shots (reads them once)
            sub = da if f is None else da.isel(train_id=f)
            img = sub.astype('float32').mean('train_id').compute().values
            title = f'mean of {sub.sizes["train_id"]} shots'
        else:
            one = da.isel(train_id=int(f))
            img = one.astype('float32').compute().values
            title = f'shot {int(f)} (train_id {int(one.train_id)})'
        SHOT_CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(file, img=img, title=title)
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
print('ok')
