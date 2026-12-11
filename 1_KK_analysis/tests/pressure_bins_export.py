"""Pressure-binned sums of the Sunday 24.4 eV series -> one compact file for local plots (10.12.2026).

packages/pressure.py, one pass per run (cached in db/run_sums_p/, 0.1 mbar fine bins, 'ffill' = the gauge reading as
measured), same rules as the KK of 02 (decided 08.12.): every shot after SKIP, saturated kept, no window, no
normalisation. Setup = the KK setup of the deck (plan1, ROI_A of 02, dark 58412).
Export per run: every fine bin (p_mean, n_shots, n_saturated) with its sum over 10-row bands of marana_dim_1
(band k = rows 1100+10k .. 1109+10k; all region borders lie on that grid) -> db/plots/pressure_kk/bins_sunday.npz.
Run:
    python tools/vsbridge.py run 1_KK_analysis/tests/pressure_bins_export.py --kernel flash --timeout 3600
"""
import sys
import time
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import os
import numpy as np
from fab.magic import config, beamtime, fl26tas   # noqa: F401
import energy_cal as ec
import pressure as pr

S0, CAL = ec.load_setup('plan1')
ROI_A = dict(marana_dim_1=slice(1100, 1550), marana_dim_2=slice(650, 1200))
REGIONS_A = dict(signal=slice(1100, 1360), between=slice(1360, 1460), reference=slice(1500, 1550))
SETUP = ec.make_setup(S0['angle'], S0['dark'], ec._roi_px(ROI_A, CAL), REGIONS_A, name='plan1')
RUNS = [58405, 58404, 58403, 58400, 58401, 58402, 58414, 58415]     # 0 mbar first
BAND = 10

out = {}
t0 = time.time()
for r in RUNS:
    ds = pr.pressure_sums(r, SETUP)
    S = np.asarray(ds['sum'].values, 'float32')                       # (group, d1, d2)
    g, n1, n2 = S.shape
    out[f'{r}_bands'] = S.reshape(g, n1 // BAND, BAND, n2).sum(2)     # (group, band, d2)
    out[f'{r}_p'] = ds.p_mean.values
    out[f'{r}_n'] = ds.n_shots.values
    out[f'{r}_nsat'] = ds.n_saturated.values
    out[f'{r}_pshot'] = ds.mbar.values[ds.used.values]                # pressure of every used shot
    print(f'{r}: {g} bins, {int(ds.n_shots.sum())} shots, p {ds.p_mean.min().item():.2f} .. '
          f'{ds.p_mean.max().item():.2f} mbar  [{time.time() - t0:.0f} s]', flush=True)
d2 = ds.marana_dim_2.values
out['d1_band0'] = np.arange(1100, 1550, BAND)
out['d2'] = d2
out['E'] = ec.energy(CAL, d2)
out['runs'] = np.array(RUNS)
os.makedirs(f'{P}/db/plots/pressure_kk', exist_ok=True)
np.savez_compressed(f'{P}/db/plots/pressure_kk/bins_sunday.npz', **out)
print('saved db/plots/pressure_kk/bins_sunday.npz', flush=True)
