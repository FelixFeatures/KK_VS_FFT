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
    _n[0]+=1; plt.gcf().savefig(f'{P}/db/plots/kk_check_{_n[0]}.png', dpi=60); plt.close('all'); print(f'[plot {_n[0]}, {time.time()-_t0:.0f} s]', flush=True)
plt.show=_save

# ---- c98e5cde
print("---- c98e5cde", flush=True)
import importlib
import energy_cal as ec
importlib.reload(marana); importlib.reload(ec)       # the package versions on jhub

SETTINGS = 'plan1'           # saved calibration settings (ec.available())
RUN = 58401
REGIONS_A = None             # None: saved regions; or dict(signal=slice(..), between=slice(..), reference=slice(..))
ROI_A = None                 # None: saved ROI; or dict(marana_dim_1=slice(..), marana_dim_2=slice(..) or energy=(e_lo, e_hi))
DARK_A = None                # None: saved dark; or a run number
REGION = 'between'           # region for the analysis below: 'signal', 'between' or 'reference'
REGION = 'signal'           # region for the analysis below: 'signal', 'between' or 'reference'
VMIN_A, VMAX_A = None, None  # colour limits of the overview plot (counts); None: 1st / 99.5th percentile
RECOMPUTE_A = False          # True: mean frame + per-train values of RUN read anew (caches overwritten)

# Reminder on how to set the ROI and REGIONS for the run loader (the calibration needs signal and reference, but the analysis below can use any region):
ROI_LOAD = dict(marana_dim_1=slice(1100, 1750), marana_dim_2=slice(650, 1200))     # total ROI (Sunday, both lobes)
REGIONS = dict(                    # along marana_dim_1 (rotated), inside ROI_LOAD; each optional, None to leave out
    signal=slice(1100, 1400),      # signal lobe: through the gas
    between=slice(1400, 1460),     # gap between the lobes
    reference=slice(1460, 1750),   # reference lobe: past the gas
)

REGGIONS_A = REGIONS 
ROI_A = ROI_LOAD

ec.describe(SETTINGS)
SETUP_A, CAL = ec.load_setup(SETTINGS)
ds_run = ec.load_run(RUN, SETTINGS, regions=REGIONS_A, roi=ROI_A, dark=DARK_A, plot=True,
                     vmin=VMIN_A, vmax=200, recompute=RECOMPUTE_A)                                         # lazy + overview plot
plt.show()


def region_da(ds, name):
    """One region of a load_run Dataset as (train_id, marana_dim_1, marana_dim_2), with photon_energy and the
    per-train coords; attrs run, bg, region, settings."""
    da = ds[name].rename({f'marana_dim_1_{name}': 'marana_dim_1'})
    da.attrs.update(run=ds.attrs['run'], bg=ds.attrs['dark'], region=name, settings=ds.attrs.get('settings', ''))
    return da


sig_roi = region_da(ds_run, REGION)
print(f'run {RUN}, region {REGION}: sig_roi {dict(sig_roi.sizes)}, '
      f'{float(sig_roi.photon_energy.min()):.3f} .. {float(sig_roi.photon_energy.max()):.3f} eV')

# before the calibration (rotation + ROI by hand):
# sig_roi = marana_load_rotated_roi(RUN, None, ANGLE_DEG=79.82259560161329,
#                                   ROI=dict(marana_dim_1=slice(1350, 1480), marana_dim_2=slice(650, 1200)))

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

# ---- kk_sel
print("---- kk_sel", flush=True)
importlib.reload(marana); importlib.reload(ec)

KK_PAIRS = [                 # (gas run, 0 mbar run): Sunday, 24.4 eV nominal, filter F5, dark 58412
            (58401, 58405),          # 50 mbar
    (58402, 58405),          # 100 mbar
]
KK_REGIONS = None            # None: as loaded above (REGIONS_A, else the saved ones); or dict(signal=, between=, reference=)
I_RANGE = None               # reference intensity per shot (counts), (lo, hi), snapped to the bins; None: per pair the
                             # range both runs cover (10..90 % of each)
N_BLOCKS = 4                 # shot blocks per run, for the error band
RECOMPUTE_KK = False         # True: read the runs again (cache overwritten)

KK_SETUP = ec.make_setup(SETUP_A['angle'], DARK_A or SETUP_A['dark'],
                         ec._roi_px(ROI_A, CAL) if ROI_A else SETUP_A['roi'],
                         KK_REGIONS or REGIONS_A or SETUP_A['regions'], name=SETTINGS)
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
    'signal', 
    'between', 
    'reference'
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

for q,d in kk.items(): print(q, 'OD pool %.2f..%.2f phi %.3f..%.3f'%(np.nanmin(d['OD_pool']),np.nanmax(d['OD_pool']),np.nanmin(d['phi_pool']),np.nanmax(d['phi_pool'])))
print('ok')
