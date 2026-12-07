"""Thresholded scan average (marana_photon_energy_scan_avg from 01_load.ipynb) on scan 58298."""
import os, sys, time
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis'); sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import matplotlib; matplotlib.use('Agg')
import numpy as np, matplotlib.pyplot as plt, dask
from fab.magic import config, beamtime, fl26tas
import runtable, background, marana
CMAP = 'nipy_spectral'

# ---- function as in the notebook cell ----
def marana_photon_energy_scan_avg(
        RUN: int,
        RUN_BG: np.ndarray | int | None = None,
        OVER_BG_FACTOR: float = 3.0,
        rt=None,
        ):
    """Average of the dark-subtracted Marana shots of RUN, per pixel only over the shots where that pixel is lit.

    A pixel of a shot counts if its dark-subtracted signal is >= OVER_BG_FACTOR * (mean of the background frame over
    all pixels). Returns (avg, count, thr): avg = mean signal of the counted shots per pixel (NaN where never lit),
    count = number of counted shots per pixel, thr = threshold in counts.
    """
    raw = fl26tas.marana.load(daq_run=RUN)                      # lazy (dask), uint16, (train_id, dim_1, dim_2)

    if RUN_BG is None:                                          # dark run from the run table
        if rt is None:
            rt = runtable.load()
        RUN_BG = background.dark_for(RUN, rt, source='auto')
    if isinstance(RUN_BG, (int, np.integer)):                   # a run number -> its mean frame
        bg = marana.mean_frame(RUN_BG)
    else:                                                       # a frame given directly (2048 x 2048)
        bg = np.asarray(RUN_BG, dtype='float32')

    thr = OVER_BG_FACTOR * float(np.mean(bg))                   # one number, e.g. 3 x 97 = 291 counts
    sig = raw.astype('float32') - bg                            # still lazy: nothing is read yet
    lit = sig >= thr                                            # bool per shot and pixel (NaN frames -> False)

    total = sig.where(lit, 0).sum('train_id', dtype='float64')  # sum of the lit values per pixel
    count = lit.sum('train_id', dtype='int32')                  # number of lit shots per pixel
    total, count = dask.compute(total, count)                   # ONE pass over all shots; returns two 2D frames

    avg = (total / count.where(count > 0)).astype('float32')    # NaN where the pixel was never lit
    avg.attrs = {'run': RUN, 'bg': RUN_BG if np.isscalar(RUN_BG) else 'array', 'thr': thr,
                 'n_trains': raw.sizes['train_id']}
    return avg, count, thr
# ------------------------------------------

RUN = 58298
t = time.time(); avg, count, thr = marana_photon_energy_scan_avg(RUN); dt = time.time() - t
print(f'{dt:.0f}s  thr {thr:.1f}  attrs {avg.attrs}')
print('count: max', int(count.max()), 'pixels with count>0', int((count > 0).sum()), '>=10', int((count >= 10).sum()))
dark = avg.attrs['bg']
plain = marana.mean_frame(RUN) - marana.mean_frame(dark)
R = dict(marana_dim_1=slice(500, 1500), marana_dim_2=slice(400, 1100))
ext = [400, 1099, 500, 1499]
fig, ax = plt.subplots(1, 4, figsize=(22, 5))
for a, img, t_ in [(ax[0], plain.isel(**R), 'plain mean of all shots'),
                   (ax[1], avg.isel(**R), f'mean of lit shots (>= {thr:.0f} counts)'),
                   (ax[2], count.isel(**R), 'number of lit shots')]:
    v = img.values; lo, hi = np.nanpercentile(v, [1, 99.5])
    im = a.imshow(v, origin='lower', cmap=CMAP, vmin=lo, vmax=hi, extent=ext, aspect='auto'); fig.colorbar(im, ax=a); a.set_title(t_)
d1 = avg.marana_dim_1.isel(marana_dim_1=R['marana_dim_1'])
ax[3].plot(d1, plain.isel(**R).mean('marana_dim_2'), label='plain mean')
ax[3].plot(d1, avg.isel(**R).where(count.isel(**R) >= 10).mean('marana_dim_2'), label='lit mean (count>=10)')
ax[3].legend(); ax[3].set_xlabel('marana_dim_1')
fig.tight_layout(); fig.savefig('../db/plots/scan_avg_check.png', dpi=60)
for d1v in (700, 900, 1000, 1200, 1350):
    print(f'dim_1={d1v}: plain {float(plain.sel(marana_dim_1=d1v, marana_dim_2=650)):.1f}  lit {float(avg.sel(marana_dim_1=d1v, marana_dim_2=650)):.1f}  count {int(count.sel(marana_dim_1=d1v, marana_dim_2=650))}')
