"""Scan 58298: undulator set wavelength per Marana train (FAB channel undulator_wavelength)."""
import os, sys
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis'); sys.path.insert(0, P + '/common')
import numpy as np, dask
from fab.magic import config, beamtime, fl26tas
RUN = 58298
w = fl26tas.undulator_wavelength.load(daq_run=RUN).compute(); print(w.dims, w.shape, w.attrs)
m = fl26tas.marana.load(daq_run=RUN)
print('wl tid', int(w.train_id[0]), int(w.train_id[-1]), 'marana tid', int(m.train_id[0]), int(m.train_id[-1]))
wm = w.reindex(train_id=m.train_id, method='ffill')
print('NaN after ffill', int(wm.isnull().sum()))
E = 1239.84198 / wm
Er = np.round(E.values, 2)
# sequence of (energy, n trains) in run order
seq = []; 
for e in Er:
    if seq and seq[-1][0] == e: seq[-1][1] += 1
    else: seq.append([e, 1])
print(len(seq), 'segments'); print([(float(a), b) for a, b in seq])
roi = m.isel(marana_dim_1=slice(900, 1050)).astype('float32').mean(['marana_dim_1', 'marana_dim_2']).compute()
gm = fl26tas.gmd_hall_fast.load(daq_run=RUN).isel(gmd_hall_fast_dim_1=0, gmd_hall_fast_dim_2=0).compute().sel(train_id=m.train_id)
print('GMD pct', np.round(np.nanpercentile(gm, [5, 50, 95]), 1), 'ROI pct', np.round(np.nanpercentile(roi, [5, 50, 95]), 1))
