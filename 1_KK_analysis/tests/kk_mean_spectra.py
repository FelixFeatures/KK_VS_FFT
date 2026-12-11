"""Mean spectra per run (08.12.): mean frame per shot of the rotated, dark-subtracted ROI over ALL shots (after SKIP;
saturated shots kept), from the ec.intensity_sums caches (no new read). Rows sorted by pressure, 0 mbar (58405) first.
Columns: mean frame, viridis, one colour scale for all runs | the same in log10 (shows the gap) | mean spectrum per
shot of each region (counts per shot, summed over its rows). eV at the bottom, px on top.
COMBINED -> db/plots/kk_mean_spectra/<time>.png (all runs), INDIVIDUAL -> <time>_per_run/mean_<p>mbar_<run>.png. Run:
    python tools/vsbridge.py run 1_KK_analysis/tests/kk_mean_spectra.py --kernel flash
"""
import os
import sys
import time
from pathlib import Path

P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import energy_cal as ec

SETTINGS = 'plan1'
ROI_A = dict(marana_dim_1=slice(1100, 1550), marana_dim_2=slice(650, 1200))      # as the loading cell of 02
REGIONS_A = dict(signal=slice(1100, 1360), between=slice(1360, 1460), reference=slice(1500, 1550))
RUNS = [58405, 58404, 58403, 58400, 58401, 58402, 58414, 58415]
COLORS = dict(signal='tab:orange', between='grey', reference='tab:cyan')
COMBINED = True              # one figure with all runs: db/plots/kk_mean_spectra/<time>.png
INDIVIDUAL = True            # one figure per run (same scales): db/plots/kk_mean_spectra/<time>_per_run/

S0, CAL = ec.load_setup(SETTINGS)
SETUP = ec.make_setup(S0['angle'], S0['dark'], ec._roi_px(ROI_A, CAL), REGIONS_A, name=SETTINGS)
ds = {r: ec.intensity_sums(r, SETUP, 4, verbose=False) for r in RUNS}
RUNS = sorted(RUNS, key=lambda r: ds[r].mbar if r != 58405 else -1)
mean = {}
for r in RUNS:
    S, n = ec.select_sums(ds[r])
    mean[r] = (S.values / n, n, int(ds[r].saturated.values.sum()))
d1 = ds[RUNS[0]].marana_dim_1.values; d2 = ds[RUNS[0]].marana_dim_2.values
E = ec.energy(CAL, d2)
o = np.argsort(E)
allv = np.concatenate([m[0].ravel() for m in mean.values()])
hi = np.percentile(allv, 99.5)
ext = [E.min(), E.max(), d1[0] - 0.5, d1[-1] + 0.5]

fig, axs = plt.subplots(len(RUNS), 3, figsize=(19, 3.1 * len(RUNS)), squeeze=False, layout='constrained',
                        sharex=True, gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
for ax, r in zip(axs, RUNS):
    F, n, nsat = mean[r]
    Fe = F[:, o]                                                        # energy increasing to the right
    im0 = ax[0].imshow(Fe, origin='lower', aspect='auto', extent=ext, cmap='viridis', vmin=0, vmax=hi)
    im1 = ax[1].imshow(np.log10(np.clip(Fe, hi * 1e-3, None)), origin='lower', aspect='auto', extent=ext,
                       cmap='viridis', vmin=np.log10(hi * 1e-3), vmax=np.log10(hi))
    for k, s in REGIONS_A.items():
        for a in ax[:2]:
            a.axhline(s.start - 0.5, color=COLORS[k], lw=0.8); a.axhline(s.stop - 0.5, color=COLORS[k], lw=0.8)
        m = (d1 >= s.start) & (d1 < s.stop)
        ax[2].plot(E[o], F[m].sum(0)[o], color=COLORS[k], lw=1, label=k)
    p = 0.0 if r == 58405 else ds[r].mbar
    lab = f'{r} ({p:.0f} mbar){"  = 0 mbar reference" if r == 58405 else ""}: {n} shots, {nsat} saturated (kept)'
    ax[0].set(title=lab, ylabel='marana_dim_1 (px)'); ax[1].set(title='log10')
    ax[2].set(title='mean spectrum per shot, rows of each region summed', ylabel='counts / shot', yscale='log',
              ylim=(1, None))
    ax[2].legend(fontsize=7)
    for a in ax:
        a.axvline(ec.HE_LINES['1s3p'], color='r', ls=':', lw=0.8)
fig.colorbar(im0, ax=axs[:, 0], label='counts / shot', shrink=0.6)
fig.colorbar(im1, ax=axs[:, 1], label='log10 counts / shot', shrink=0.6)
for a in axs[0]:
    with np.errstate(divide='ignore', invalid='ignore'):
        sec = a.secondary_xaxis('top', functions=(lambda e: ec.pixel(CAL, e), lambda p_: ec.energy(CAL, p_)))
    sec.set_xlabel('marana_dim_2 (px)')
for a in axs[-1]:
    a.set_xlabel('photon energy (eV)')
fig.suptitle(f'mean per shot over ALL shots (first {ec.SKIP} skipped, saturated kept), dark {SETUP["dark"]}, '
             f'settings {SETTINGS}; one colour scale for all runs', fontsize=12)
out = Path(P) / 'db' / 'plots' / 'kk_mean_spectra'
out.mkdir(parents=True, exist_ok=True)
f = out / f'{time.strftime("%Y-%m-%d_%H%M%S")}.png'
if COMBINED:
    fig.savefig(f, dpi=90)
    print('saved', f, flush=True)
plt.close(fig)

# ---- one figure per run (same colour scales and the same spectrum y-range for all runs) ----------------------------
specs = {r: {k: mean[r][0][(d1 >= s.start) & (d1 < s.stop)].sum(0) for k, s in REGIONS_A.items()} for r in RUNS}
ymax = max(v.max() for sp in specs.values() for v in sp.values()) * 2
for r in (RUNS if INDIVIDUAL else []):
    F, n, nsat = mean[r]
    Fe = F[:, o]
    fig, ax = plt.subplots(1, 3, figsize=(19, 3.6), layout='constrained', gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    im0 = ax[0].imshow(Fe, origin='lower', aspect='auto', extent=ext, cmap='viridis', vmin=0, vmax=hi)
    im1 = ax[1].imshow(np.log10(np.clip(Fe, hi * 1e-3, None)), origin='lower', aspect='auto', extent=ext,
                       cmap='viridis', vmin=np.log10(hi * 1e-3), vmax=np.log10(hi))
    for k, s in REGIONS_A.items():
        for a in ax[:2]:
            a.axhline(s.start - 0.5, color=COLORS[k], lw=0.8); a.axhline(s.stop - 0.5, color=COLORS[k], lw=0.8)
        ax[2].plot(E[o], specs[r][k][o], color=COLORS[k], lw=1, label=k)
    p = 0.0 if r == 58405 else ds[r].mbar
    ax[0].set(title=f'{r} ({p:.0f} mbar){" = 0 mbar reference" if r == 58405 else ""}: {n} shots, {nsat} saturated (kept)',
              ylabel='marana_dim_1 (px)')
    ax[1].set(title='log10')
    ax[2].set(title='mean spectrum per shot, rows of each region summed', ylabel='counts / shot', yscale='log',
              ylim=(1, ymax))
    ax[2].legend(fontsize=7)
    fig.colorbar(im0, ax=ax[0], label='counts / shot')
    fig.colorbar(im1, ax=ax[1], label='log10 counts / shot')
    for a in ax:
        a.axvline(ec.HE_LINES['1s3p'], color='r', ls=':', lw=0.8)
        a.set_xlim(E.min(), E.max()); a.set_xlabel('photon energy (eV)')
        with np.errstate(divide='ignore', invalid='ignore'):
            sec = a.secondary_xaxis('top', functions=(lambda e: ec.pixel(CAL, e), lambda p_: ec.energy(CAL, p_)))
        sec.set_xlabel('marana_dim_2 (px)')
    fr = out / f'{f.stem}_per_run'
    fr.mkdir(exist_ok=True)
    fig.savefig(fr / f'mean_{p:05.0f}mbar_{r}.png', dpi=110)
    plt.close(fig)
if INDIVIDUAL:
    print('per run in', out / f'{f.stem}_per_run', flush=True)
