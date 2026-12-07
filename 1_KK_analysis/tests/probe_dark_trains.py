"""Are there FEL-off trains inside a signal run, and do they look like the dark run?"""
import os, sys, time
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis'); sys.path.insert(0, P + '/common')
import numpy as np, dask
from fab.magic import config, beamtime, fl26tas
RUN, DARK = 58039, 58038
R1, R2 = slice(500, 800), slice(450, 900)      # signal ROI (dim_1, dim_2)
O1, O2 = slice(1300, 1900), slice(1300, 1900)  # off-signal region
m = fl26tas.marana.load(daq_run=RUN)
gf = fl26tas.gmd_hall_fast.load(daq_run=RUN).isel(gmd_hall_fast_dim_1=0, gmd_hall_fast_dim_2=0)
gs = fl26tas.gmd_hall_slow.load(daq_run=RUN); print('gmd slow', gs.dims, gs.shape)
t = time.time()
roi = m.isel(marana_dim_1=R1, marana_dim_2=R2).astype('float32').mean(['marana_dim_1', 'marana_dim_2'])
off = m.isel(marana_dim_1=O1, marana_dim_2=O2).astype('float32').mean(['marana_dim_1', 'marana_dim_2'])
roi, off, gf = dask.compute(roi, off, gf); print(f'{time.time()-t:.0f}s')
g = gf.sel(train_id=roi.train_id)
print('GMD fast pct 0/5/25/50/75/95/100:', np.round(np.nanpercentile(g, [0,5,25,50,75,95,100]), 2))
print('ROI mean pct:', np.round(np.nanpercentile(roi, [0,5,25,50,75,95,100]), 1))
print('OFF mean pct:', np.round(np.nanpercentile(off, [0,5,25,50,75,95,100]), 2))
for sh in (-2, -1, 0, 1, 2):
    gg = np.roll(g.values, sh); ok = np.isfinite(gg) & np.isfinite(roi.values)
    print(f'shift {sh:+d}: corr(GMD, ROI) = {np.corrcoef(gg[ok], roi.values[ok])[0,1]:.3f}')
h, e = np.histogram(roi.values, bins=30); print('ROI hist edges', np.round(e[[0,5,10,15,20,30]],1)); print('ROI hist', h)
for thr in (0.2, 0.5, 1.0):
    sel = g.values < thr; print(f'GMD<{thr}: {sel.sum()} trains, ROI mean {roi.values[sel].mean():.1f} (pct5/50/95 {np.round(np.percentile(roi.values[sel],[5,50,95]),1)})')
# trains with lowest ROI signal (photon-off by camera)
lo = np.argsort(roi.values)[:20]; print('20 lowest-ROI trains idx', np.sort(lo), 'ROI', np.round(np.sort(roi.values)[:20],1), 'GMD', np.round(g.values[lo],2))
d = fl26tas.marana.load(daq_run=DARK)
droi = d.isel(marana_dim_1=R1, marana_dim_2=R2).astype('float32').mean(['marana_dim_1','marana_dim_2'])
doff = d.isel(marana_dim_1=O1, marana_dim_2=O2).astype('float32').mean(['marana_dim_1','marana_dim_2'])
droi, doff = dask.compute(droi, doff)
print('DARK run ROI pct:', np.round(np.nanpercentile(droi, [0,5,50,95,100]), 2), ' OFF pct:', np.round(np.nanpercentile(doff, [0,5,50,95,100]), 2))
# time structure: ROI along the run (blocks of 250)
print('ROI mean per 250-train block:', np.round([roi.values[i:i+250].mean() for i in range(0, len(roi), 250)], 1))
print('GMD mean per 250-train block:', np.round([np.nanmean(g.values[i:i+250]) for i in range(0, len(g), 250)], 2))
