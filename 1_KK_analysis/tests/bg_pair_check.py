import os, sys
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis')
sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import numpy as np
import marana
from fab.magic import config, beamtime, fl26tas  # noqa
W = (slice(797, 1195), slice(462, 1063))
for run, bg in [(58203, 58206), (58203, 58205), (58211, 58215), (58225, 58222), (58225, 58226), (58204, 58206)]:
    try:
        s = (marana.mean_frame(run) - marana.mean_frame(bg)).values[W]
        print(f'{run} - {bg}: min {s.min():7.1f}, max {s.max():7.1f}, px < -10: {(s < -10).sum():6d}, '
              f'mean bg-light in window {float((marana.mean_frame(bg).values[W] - 98.3).mean()):6.1f}')
    except Exception as e:
        print(run, bg, type(e).__name__, e)
