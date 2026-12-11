"""Check of packages/pressure.py (08.12.): readings per run, pressure per shot ('ffill' / 'interp'), one pass per run
(58404, 58403, 58405), pooling into a coarse grid. Prints only, no plot. Run:
    python tools/vsbridge.py run 1_KK_analysis/tests/pressure_check.py --kernel flash --push 1_KK_analysis/packages/pressure.py
"""
import sys
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import numpy as np
import energy_cal as ec
import pressure as pr

S0, CAL = ec.load_setup('plan1')
ROI_A = dict(marana_dim_1=slice(1100, 1550), marana_dim_2=slice(650, 1200))
REGIONS_A = dict(signal=slice(1100, 1360), between=slice(1360, 1460), reference=slice(1500, 1550))
SETUP = ec.make_setup(S0['angle'], S0['dark'], ec._roi_px(ROI_A, CAL), REGIONS_A, name='plan1')

for r in (58404, 58403, 58405):
    s = pr.readings(r)
    dt = np.diff(s.index.values)
    pf = pr.shot_pressure(r, mode='ffill'); pi = pr.shot_pressure(r, mode='interp')
    print(f'{r}: {len(s)} readings, median every {np.median(dt):.0f} trains, values {s.min():.2f} .. {s.max():.2f} mbar; '
          f'per shot ffill {np.nanmin(pf):.2f} .. {np.nanmax(pf):.2f}, interp {np.nanmin(pi):.2f} .. {np.nanmax(pi):.2f}, '
          f'{len(np.unique(np.round(pf, 3)))} distinct values', flush=True)

b = pr.bin_runs([58405, 58404, 58403], SETUP, edges=np.arange(-2, 16, 1.0))
print(b[['n_shots', 'n_saturated', 'p_mean', 'p_lo', 'p_hi', 'runs']].to_dataframe().to_string(), flush=True)
sp = pr.region_spectra(b, SETUP, 'between')
print('region_spectra between:', dict(sp.sizes), 'max', float(sp.max()), flush=True)
print('mean_frames:', dict(pr.mean_frames(b).sizes), flush=True)
