"""Do the closed-shutter runs contain FEL light? Compare each dark's mean frame with its own flat level."""
import os, sys
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis')
sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import numpy as np
import runtable, background, marana
from fab.magic import config, beamtime, fl26tas  # noqa
rt = runtable.load()
W = (slice(797, 1195), slice(462, 1063))          # raw window of the user's ROI
for d in background.dark_runs(rt):
    try:
        m = marana.mean_frame(d).values
    except Exception as e:
        print(d, 'no data', type(e).__name__); continue
    if m.shape != (2048, 2048):
        print(d, 'frame', m.shape, '(commissioning, skipped)'); continue
    base = np.median(m)
    w = m[W] - base
    print(f'{d} {str(rt.loc[d, "logbook_day"]):<17s} n={marana.mean_frame(d).attrs["n_trains"]:5d} median {base:6.1f} '
          f'window: max-median {w.max():7.1f}, 99.9% {np.percentile(w, 99.9):6.1f}, px > +10: {(w > 10).sum():6d}  '
          f'| run-table: {rt.loc[d, "type"]}, {rt.loc[d, "target"]}, {rt.loc[d, "pressure_measured_mbar"]:.0f} mbar')
for run, dk in [(58203, 58173), (58203, 58038), (58203, 58074)]:
    s = (marana.mean_frame(run) - marana.mean_frame(dk)).values[W]
    print(f'{run} - {dk}: min {s.min():7.1f}, 0.1% {np.percentile(s, 0.1):6.1f}, px < -10: {(s < -10).sum()}')
