import time; _T=time.time()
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
print(f"setup cell {time.time()-_T:.0f} s", flush=True); _T=time.time()
plt.show=lambda: plt.close("all")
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
    signal=slice(1100, 1380),      # signal lobe: through the gas
    between=slice(1380, 1460),     # gap between the lobes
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
print(f'before load_run {time.time()-_T:.0f} s', flush=True); _T=time.time()
ds_runs = {r: ec.load_run(r, SETUP_RUNS, CAL, recompute=RECOMPUTE_A) for r in RUNS}  # lazy
print(f'load_run x{len(RUNS)} {time.time()-_T:.0f} s', flush=True); _T=time.time()
ec.plot_run(RUNS, SETUP_RUNS, CAL, vmin=VMIN_A, vmax=VMAX_A, recompute=RECOMPUTE_A)  # mean over the runs
plt.show()

print(f'plot {time.time()-_T:.0f} s', flush=True); _T=time.time()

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
print(f'rest {time.time()-_T:.0f} s')
