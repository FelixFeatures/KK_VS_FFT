"""OD old vs new (08.12.), only from the caches of ec.intensity_sums, nothing is read from the raw data:
  old = saturated shots dropped (cache folders without '_kept') + intensity window 10..90 % of both runs,
  new = all shots (after SKIP), saturated kept, no window.
Per run (rows sorted by pressure), 0 mbar run 58405, mean per shot. Columns: 'between' pooled full range | 'between'
pooled zoom on 1s3p | the three regions pooled (new) | OD of ALL ROI rows summed (new; light that is only moved
between rows cancels here). Figure -> db/plots/kk_old_vs_new/<time>.png. Run:
    python tools/vsbridge.py run 1_KK_analysis/tests/kk_old_vs_new.py --kernel flash
"""
import json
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
import analysis as an

SETTINGS = 'plan1'
ROI_A = dict(marana_dim_1=slice(1100, 1550), marana_dim_2=slice(650, 1200))      # as the loading cell of 02
REGIONS_A = dict(signal=slice(1100, 1360), between=slice(1360, 1460), reference=slice(1500, 1550))
GAS = [58404, 58403, 58400, 58401, 58402, 58414, 58415]
VAC = 58405
COLORS = dict(signal='tab:orange', between='grey', reference='tab:cyan')

S0, CAL = ec.load_setup(SETTINGS)
SETUP = ec.make_setup(S0['angle'], S0['dark'], ec._roi_px(ROI_A, CAL), REGIONS_A, name=SETTINGS)


def load(d):
    """intensity_sums Dataset-like dict from a cache folder: sum per group, I_lo/I_hi, n_shots, I_ref per shot."""
    meta = json.loads((d / 'meta.json').read_text())
    g = meta['groups']
    return dict(sum=np.load(d / 'sums.npy', mmap_mode='r'), I_lo=np.array(g['I_lo']), I_hi=np.array(g['I_hi']),
                n=np.array(g['n_shots']), I_ref=np.load(d / 'shots.npz')['I_ref'], mbar=meta['mbar'],
                d1=np.arange(*meta['d1']), d2=np.arange(*meta['d2']))


def mean_frame(z, win=None):
    sel = np.ones(len(z['n']), bool)
    if win is not None:
        sel &= (z['I_lo'] >= win[0] * (1 - 1e-9)) & (z['I_hi'] <= win[1] * (1 + 1e-9))
    return np.asarray(z['sum'][sel], 'float64').sum(0) / z['n'][sel].sum(), int(z['n'][sel].sum())


def rows(z, frame, sl):
    m = (z['d1'] >= sl.start) & (z['d1'] < sl.stop)
    return frame[m].sum(0)


new_dir = lambda r: an.ibin_dir(r, SETUP, 4)
old_dir = lambda r: Path(str(new_dir(r)).replace('_kept', ''))
for r in GAS + [VAC]:
    print(r, 'new', new_dir(r).exists(), 'old', old_dir(r).exists(), flush=True)

new = {r: load(new_dir(r)) for r in GAS + [VAC]}
old = {r: load(old_dir(r)) for r in GAS + [VAC] if (old_dir(r) / 'meta.json').exists()}
E = ec.energy(CAL, new[VAC]['d2'])
GAS = sorted(GAS, key=lambda r: new[r]['mbar'])

fig, axs = plt.subplots(len(GAS), 4, figsize=(20, 3.0 * len(GAS)), squeeze=False, layout='constrained')
for ax, g in zip(axs, GAS):
    Fv, nv = mean_frame(new[VAC]); Fg, ng = mean_frame(new[g])
    with np.errstate(divide='ignore', invalid='ignore'):
        od_new = {k: -np.log(rows(new[g], Fg, s) / rows(new[VAC], Fv, s)) for k, s in REGIONS_A.items()}
        od_all = -np.log(Fg.sum(0) / Fv.sum(0))
        txt = f'new: {ng} / {nv} shots'
        if g in old and VAC in old:
            Ig, Iv = old[g]['I_ref'], old[VAC]['I_ref']
            lo = max(np.nanpercentile(Ig, 10), np.nanpercentile(Iv, 10))
            hi = min(np.nanpercentile(Ig, 90), np.nanpercentile(Iv, 90))
            win = ec.bin_window((lo, hi))
            Fgo, ngo = mean_frame(old[g], win); Fvo, nvo = mean_frame(old[VAC], win)
            od_old = -np.log(rows(old[g], Fgo, REGIONS_A['between']) / rows(old[VAC], Fvo, REGIONS_A['between']))
            txt += f';  old: {ngo} / {nvo}'
        else:
            od_old = None
    for a, (lo_, hi_) in zip(ax[:2], [(E.min(), E.max()), (22.85, 23.35)]):
        if od_old is not None:
            a.plot(E, od_old, color='C3', lw=1, ls='--', label='old (sat dropped, window)')
        a.plot(E, od_new['between'], color='k', lw=1, label='new (all shots)')
        a.set_xlim(lo_, hi_)
    for k, od in od_new.items():
        ax[2].plot(E, od, color=COLORS[k], lw=1, label=k)
    ax[3].plot(E, od_all, color='k', lw=1, label='all ROI rows')
    m = new[g]['mbar']
    ax[0].set(ylabel='OD', title=f'{g} ({m:.0f} mbar) / {VAC}: between, full   [{txt}]')
    ax[1].set(title='between, zoom 1s3p'); ax[2].set(title='new: regions pooled')
    ax[3].set(title='new: all ROI rows summed (moved light cancels)')
    for a in ax:
        a.axvline(ec.HE_LINES['1s3p'], color='r', ls=':', lw=0.8); a.axhline(0, color='grey', lw=0.5)
        a.legend(fontsize=7)
    ax[2].set_xlim(22.6, 23.6); ax[3].set_xlim(22.6, 23.6)
for a in axs[-1]:
    a.set_xlabel('photon energy (eV)')
out = Path(P) / 'db' / 'plots' / 'kk_old_vs_new'
out.mkdir(parents=True, exist_ok=True)
f = out / f'{time.strftime("%Y-%m-%d_%H%M%S")}.png'
fig.savefig(f, dpi=90)
print('saved', f, flush=True)
