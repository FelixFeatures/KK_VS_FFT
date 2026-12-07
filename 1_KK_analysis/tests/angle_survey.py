"""Survey: rotation angle per data set, found automatically from the dark-subtracted mean frame.

For each angle the mean frame is rotated (marana convention) and projected onto marana_dim_2 (mean over the rows that
carry signal). Spectral lines are sharpest in that projection when they are vertical: score = energy of the
high-pass filtered projection / energy of the projection. Coarse 0..180 deg on a 4x binned frame, then fine +-2 deg.
Validated on 58298 (fine-tuned by hand: 79.82 deg).
"""
import os, sys, time
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis')
sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import numpy as np
from scipy import ndimage
import runtable, background, marana
from fab.magic import config, beamtime, fl26tas  # noqa

rt = runtable.load()
RUNS = [58298, 58325, 58339, 58343, 58342, 58400, 58406, 58405, 58203, 58211, 58225, 58206, 58314]


def score(frame, angle, binning):
    r = marana._rotate_frames(frame, angle)
    rows = np.nanmean(r, axis=1)
    on = rows > 0.2 * np.nanmax(rows)                                   # rows with signal
    p = np.nanmean(r[on], axis=0)
    p = np.nan_to_num(p)
    hp = p - ndimage.gaussian_filter1d(p, 12 / binning)
    return float((hp ** 2).sum() / max((p ** 2).sum(), 1e-12))


for run in RUNS:
    t = time.time()
    dark = background.dark_for(run, rt, source='auto')
    f = (marana.mean_frame(run) - marana.mean_frame(dark)).values.astype('float32')
    f = np.clip(f - np.nanmedian(f), 0, None)
    small = f[:2048 // 4 * 4, :2048 // 4 * 4].reshape(512, 4, 512, 4).mean((1, 3))
    coarse = np.arange(0, 180, 2.0)
    sc = np.array([score(small, a, 4) for a in coarse])
    best = []
    for a0 in coarse[np.argsort(sc)[::-1][:2]]:                         # two best coarse candidates
        fine = np.arange(a0 - 2, a0 + 2.01, 0.1)
        sf = np.array([score(small, a, 4) for a in fine])
        a1 = fine[np.argmax(sf)]
        fine2 = np.arange(a1 - 0.3, a1 + 0.31, 0.05)                    # full resolution
        sf2 = np.array([score(f, a, 1) for a in fine2])
        best.append((fine2[np.argmax(sf2)], sf2.max()))
    best.sort(key=lambda x: -x[1])
    p = rt.loc[run, 'pressure_measured_mbar']; e = rt.loc[run, 'photonE_nominal_eV']
    print(f'{run}  dark {dark}  {rt.loc[run, "logbook_day"]:<17s} {rt.loc[run, "config"]:<10s} '
          f'p {p:6.0f}  E {e:5.2f}  signal max {np.nanmax(f):7.0f}  ->  angle {best[0][0]:7.2f} (score {best[0][1]:.3g}), '
          f'2nd {best[1][0]:7.2f} ({best[1][1]:.3g})   [{time.time() - t:.0f} s]', flush=True)
