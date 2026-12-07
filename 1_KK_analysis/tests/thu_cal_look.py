"""Thursday (sample+ref, hole and slit): rotated mean frames of all runs at different photon energies, to find the
features that stay at a fixed pixel (absorption / emission lines -> energy calibration) and those that move (SASE).

Mean frame per run (cached), - dark 58173, rotated by ANGLE (marana convention, energy along marana_dim_2 after the
rotation), cropped to the union of the lit areas. Saves db/thu_cal_look.npz (rotated crops + profiles) and plots.
"""
import os, sys, time
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis')
sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import numpy as np
from scipy import ndimage
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import runtable, marana, paths
from fab.magic import config, beamtime, fl26tas  # noqa

rt = runtable.load()
RUNS = [58200, 58202, 58203, 58204, 58206, 58207, 58208, 58210, 58211, 58212, 58213, 58214, 58215, 58217, 58218,
        58219, 58220, 58221, 58222, 58225, 58226, 58229, 58241, 58242]
DARK, ANGLE = 58173, 80.5
OUT = paths.DB / 'plots'

bg = marana.mean_frame(DARK)
rot = {}
for run in RUNS:
    t = time.time()
    m = marana.mean_frame(run) - bg
    rot[run] = marana.straighten(m, ANGLE, mode='rotate').values
    print(run, f'{time.time() - t:.0f} s', flush=True)

lit = np.zeros_like(next(iter(rot.values())), bool)
for a in rot.values():
    s = ndimage.gaussian_filter(np.nan_to_num(a), 6)
    lit |= s > 0.03 * np.percentile(s, 99.9)
r1, r2 = np.where(lit.any(1))[0], np.where(lit.any(0))[0]
b1, b2 = slice(max(r1[0] - 20, 0), r1[-1] + 21), slice(max(r2[0] - 20, 0), r2[-1] + 21)
print('common crop (rotated frame): marana_dim_1', b1, 'marana_dim_2', b2)
crops = np.stack([np.nan_to_num(rot[r][b1, b2]) for r in RUNS]).astype('float32')
E = np.array([rt.loc[r, 'photonE_nominal_eV'] for r in RUNS])
p = np.array([rt.loc[r, 'pressure_measured_mbar'] for r in RUNS])
np.savez_compressed(paths.DB / 'thu_cal_look.npz', crops=crops, runs=np.array(RUNS), E_nominal=E, p_mbar=p,
                    d1=np.arange(b1.start, b1.stop), d2=np.arange(b2.start, b2.stop), angle=ANGLE, dark=DARK)

n = len(RUNS); nc = 6; nr = int(np.ceil(n / nc))
fig, axs = plt.subplots(nr, nc, figsize=(4 * nc, 3.2 * nr), layout='constrained', squeeze=False)
for i, (ax, r) in enumerate(zip(axs.flat, RUNS)):
    c = crops[i]
    ax.imshow(c, origin='lower', cmap='nipy_spectral', aspect='auto', vmin=0, vmax=np.percentile(c, 99.7),
              extent=[b2.start, b2.stop, b1.start, b1.stop])
    ax.set_title(f'{r}: {E[i]:.2f} eV nom, {p[i]:.0f} mbar', fontsize=9)
for ax in axs.flat[n:]:
    ax.axis('off')
fig.suptitle(f'Thursday sample+ref: mean frames - dark {DARK}, rotated {ANGLE} deg (energy along marana_dim_2)')
fig.savefig(OUT / 'thu_cal_look.png', dpi=55)
print('done')
