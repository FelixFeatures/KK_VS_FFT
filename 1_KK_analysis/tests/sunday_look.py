"""Sunday sample+ref set: which lobes are on the chip, how bright, and is 1s3p visible?

Mean frames (cached, marana.mean_frame) of the calibration scans 58385 / 58389 and of 58404 (2 mbar) / 58405 (0 mbar),
dark 58412, rotated by 79.82 deg (energy along marana_dim_2). Per run: rotated frame (log colours), spatial profile
(mean over the energy axis) with the lobes found, and the spectrum of each lobe. Lobe spectra of 58404 / 58405
-> -ln(ratio) to look for 1s3p. Writes db/plots/sunday_look/sunday_look.png and prints lobe positions / brightness.
"""
import os, sys
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis')
sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import numpy as np
from scipy import ndimage, signal
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import marana, paths
from fab.magic import config, beamtime, fl26tas  # noqa

RUNS = [58385, 58389, 58404, 58405]
DARK = 58412
ANGLE = 79.82
OUT = paths.DB / 'plots' / 'sunday_look'
OUT.mkdir(parents=True, exist_ok=True)

bg = marana.mean_frame(DARK)
rot, lobes = {}, {}
for run in RUNS:
    f = marana.mean_frame(run) - bg
    r = marana.straighten(f, ANGLE, mode='rotate').compute().values.astype('float32')
    r -= np.nanmedian(r)                                           # residual offset
    rot[run] = r
    prof = ndimage.gaussian_filter1d(np.nan_to_num(np.nanmean(r, axis=1)), 3)    # spatial profile (dim_1)
    pk, pr = signal.find_peaks(prof, height=0.03 * prof.max(), distance=40, prominence=0.02 * prof.max())
    lob = []
    for p in pk:
        half = prof[p] / 2
        lo = p
        while lo > 0 and prof[lo] > half: lo -= 1
        hi = p
        while hi < len(prof) - 1 and prof[hi] > half: hi += 1
        lob.append((p, lo, hi, float(prof[p])))
    lobes[run] = (prof, lob)
    print(f'run {run}: max {np.nanmax(r):.0f} counts; lobes (dim_1 peak, FWHM rows, peak of row mean):')
    for p, lo, hi, h in lob:
        sp = np.nanmean(r[lo:hi + 1], axis=0)
        on = np.where(sp > 0.1 * np.nanmax(sp))[0]
        print(f'   dim_1 {p} [{lo}..{hi}]  row-mean peak {h:.2f}  spectrum max {np.nanmax(sp):.1f}  '
              f'dim_2 extent {on[0] if len(on) else -1}..{on[-1] if len(on) else -1}')

fig, ax = plt.subplots(len(RUNS), 3, figsize=(20, 4.2 * len(RUNS)), gridspec_kw=dict(width_ratios=[2, 1, 2]))
for i, run in enumerate(RUNS):
    r = rot[run]
    v = np.log10(np.clip(r, 0.1, None))
    ax[i, 0].imshow(v, origin='lower', cmap='nipy_spectral', vmin=np.nanpercentile(v, 50), vmax=np.nanpercentile(v, 99.9))
    ax[i, 0].set(title=f'{run} - {DARK}, rotated {ANGLE}: log10 counts', xlabel='dim_2 (energy)', ylabel='dim_1')
    prof, lob = lobes[run]
    ax[i, 1].semilogx(np.clip(prof, 1e-3, None), np.arange(len(prof)))
    for p, lo, hi, h in lob:
        ax[i, 1].axhspan(lo, hi, alpha=0.2); ax[i, 0].axhspan(lo, hi, fill=False, ec='w', lw=0.6)
    ax[i, 1].set(title='spatial profile (mean over dim_2)', xlabel='counts', ylabel='dim_1')
    for p, lo, hi, h in lob:
        ax[i, 2].plot(np.nanmean(r[lo:hi + 1], axis=0), label=f'lobe dim_1 {p}')
    ax[i, 2].set(title='spectrum per lobe (mean over its FWHM rows)', xlabel='dim_2', ylabel='counts'); ax[i, 2].legend()
fig.tight_layout(); fig.savefig(OUT / 'sunday_look.png', dpi=70)

# 58404 / 58405: same lobes (taken from 58405), -ln of the normalised ratio
fig, ax = plt.subplots(1, 2, figsize=(16, 4.5))
for p, lo, hi, h in lobes[58405][1]:
    s = np.nanmean(rot[58404][lo:hi + 1], axis=0); s0 = np.nanmean(rot[58405][lo:hi + 1], axis=0)
    ok = s0 > 0.2 * np.nanmax(s0)
    x = np.where(ok)[0]
    od = -np.log(np.clip(s[ok] / np.nansum(s[ok]), 1e-9, None) / np.clip(s0[ok] / np.nansum(s0[ok]), 1e-9, None))
    ax[0].plot(x, s[ok] / np.nansum(s[ok]), label=f'58404 lobe {p}'); ax[0].plot(x, s0[ok] / np.nansum(s0[ok]), '--', label=f'58405 lobe {p}')
    ax[1].plot(x, od, label=f'lobe dim_1 {p}')
ax[0].set(title='normalised lobe spectra', xlabel='dim_2'); ax[0].legend()
ax[1].set(title='-ln(58404 / 58405), each normalised to its sum (1s3p?)', xlabel='dim_2'); ax[1].legend()
fig.tight_layout(); fig.savefig(OUT / 'od_58404.png', dpi=70)
print('saved', OUT)
