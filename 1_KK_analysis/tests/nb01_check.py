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

fig, ax = plt.subplots(2, 1, figsize=(12, 4.5), sharex=True)
ax[0].plot(E.values, lw=0.8); ax[0].set_ylabel('photon energy (eV)')
ax[1].plot(g.values, ',', alpha=0.5); ax[1].set(ylabel='GMD (uJ)', xlabel='Marana train #')
ax[0].set_title(f'run {RUN}')
fig.tight_layout()

N_DARK = 100         # None: all dark trains; e.g. 200 for a quick look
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

def show(frames, titles, ncol=3, clim=None, suptitle=''):
    n = len(frames)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.2 * nrow), squeeze=False)
    if clim is None:
        clim = np.nanpercentile(np.concatenate([np.ravel(f) for f in frames]), [1, 99.9])
    for ax, f, t in zip(axs.flat, frames, titles):
        im = ax.imshow(f, cmap=CMAP, origin='lower', vmin=clim[0], vmax=clim[1], extent=EXTENT, aspect='auto')
        ax.set_title(t, fontsize=9)
        fig.colorbar(im, ax=ax)
    for ax in axs.flat[n:]:
        ax.axis('off')
    fig.suptitle(suptitle)
    fig.tight_layout()
    return fig

ntr = sig.sizes['train_id']
pick = list(np.linspace(0, ntr - 1, 3).astype(int)) + list(np.argsort(np.nan_to_num(g.values, nan=-1))[-3:][::-1])
shots = dask.compute(*[view.isel(train_id=i).data for i in pick])
titles = [f'train #{i}, {float(E[i]):.1f} eV, GMD {float(g[i]):.1f} uJ' for i in pick]
show(shots, titles, suptitle=f'run {RUN} - dark {DARK}: single shots (top: spread over run, bottom: highest GMD)');

SKIP = 5             # trains dropped after every energy change

change = np.r_[True, E.values[1:] != E.values[:-1]]
since = np.arange(ntr) - np.maximum.accumulate(np.where(change, np.arange(ntr), 0))   # trains since last change
good = since >= SKIP
energies = np.unique(E.values[good])
idx = {e: np.where(good & (E.values == e))[0] for e in energies}
print(f'{good.sum()} of {ntr} trains used; per energy: {min(len(v) for v in idx.values())} .. '
      f'{max(len(v) for v in idx.values())} trains')

avg_E = dask.compute(*[view.isel(train_id=idx[e]).mean('train_id').data for e in energies])
avg_E = np.stack(avg_E)                    # (energy, dim_1, dim_2) in ROI

# 2D average for a selection of energies (common colour scale)
N_SHOW = 9
sel = np.linspace(0, len(energies) - 1, min(N_SHOW, len(energies))).astype(int)
show([avg_E[i] for i in sel], [f'{energies[i]:.1f} eV, {len(idx[energies[i]])} trains' for i in sel],
     clim=np.nanpercentile(avg_E[sel], [1, 99.9]), suptitle=f'run {RUN} - dark {DARK}: averages per photon energy');

# spectral map: mean over dim_2 (both half-beams) vs dispersive pixel, for every photon energy
d1 = view.marana_dim_1.values
spec = np.nanmean(avg_E, axis=2)           # (energy, dim_1)
fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={'width_ratios': [1.3, 1]})
m = ax[0].pcolormesh(d1, energies, spec, cmap=CMAP, shading='nearest',
                     vmin=np.nanpercentile(spec, 1), vmax=np.nanpercentile(spec, 99.9))
fig.colorbar(m, ax=ax[0], label='counts')
ax[0].set(xlabel='marana_dim_1 (dispersive)', ylabel='photon energy (eV)', title=f'run {RUN}: mean over dim_2')
for i in sel:
    ax[1].plot(d1, spec[i], lw=0.8, label=f'{energies[i]:.1f} eV')
ax[1].set(xlabel='marana_dim_1 (dispersive)', ylabel='counts', title='spectra'); ax[1].legend(fontsize=7)
fig.tight_layout()

E_AVG = None         # eV; None: the energy with most trains
e0 = energies[np.argmax([len(idx[e]) for e in energies])] if E_AVG is None else energies[np.argmin(abs(energies - E_AVG))]
N_AVG = [1, 10, 50, 100, None]           # None: all trains of that energy
ii = idx[e0]
ns = [len(ii) if n is None else min(n, len(ii)) for n in N_AVG]
avgs = dask.compute(*[view.isel(train_id=ii[:n]).mean('train_id').data for n in ns])
show(avgs, [f'{e0:.1f} eV: mean of first {n} trains' for n in ns], clim=np.nanpercentile(avgs[-1], [1, 99.9]),
     suptitle=f'run {RUN} - dark {DARK}: averages at {e0:.1f} eV (colour scale of the full mean)');

os.makedirs('../db/plots', exist_ok=True)
for k in plt.get_fignums(): plt.figure(k).savefig(f'../db/plots/nb01_test_{k}.png', dpi=60)
print('figs', plt.get_fignums())
