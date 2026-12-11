"""Layout of the two beams in Friday series A (08.12.): mean frames (first 2000 shots, cached) of 58247 (0 mbar),
58246 (30), 58244 (131), 58252 (506 mbar) - dark 58173, rotated by the Friday angle; log maps + row and column
profiles, to choose ROI and regions. Figure -> db/plots/series_check/layout_<time>.png. Run:
    python tools/vsbridge.py run 1_KK_analysis/tests/series_A_layout.py --kernel flash --timeout 3600
"""
import sys, time
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from fab.magic import config, beamtime, fl26tas   # noqa: F401
import marana

ANGLE, DARK, N = 80.80763406241236, 58173, 2000
RUNS = [(58247, 0), (58246, 30), (58244, 131), (58252, 506)]
R1, R2 = (950, 1650), (200, 1100)                 # rows, columns shown (rotated frame)
bg = marana.mean_frame(DARK)
imgs = {}
for r, p in RUNS:
    m = marana.mean_frame(r, n_trains=N)
    imgs[r] = marana.straighten(m - bg, ANGLE, mode='rotate').compute().isel(
        marana_dim_1=slice(*R1), marana_dim_2=slice(*R2))
fig, axs = plt.subplots(3, len(RUNS), figsize=(5.2 * len(RUNS), 13), layout='constrained',
                        gridspec_kw=dict(height_ratios=[2.2, 1, 1]))
for j, (r, p) in enumerate(RUNS):
    a = imgs[r]
    v = np.log10(np.clip(a.values, 1, None))
    im = axs[0, j].imshow(v, origin='lower', aspect='auto', cmap='viridis', vmin=0, vmax=np.nanpercentile(v, 99.8),
                          extent=[R2[0], R2[1], R1[0], R1[1]])
    axs[0, j].set(title=f'{r} ({p} mbar): log10 counts/shot', xlabel='marana_dim_2 (px)', ylabel='marana_dim_1 (px)')
    for y in range(R1[0], R1[1], 50):
        axs[0, j].axhline(y, color='w', lw=0.3, alpha=0.4)
    fig.colorbar(im, ax=axs[0, j])
    prof = a.sel(marana_dim_2=slice(400, 700)).mean('marana_dim_2')
    axs[1, j].semilogy(prof.marana_dim_1, np.clip(prof.values, 0.1, None), 'k', lw=1)
    axs[1, j].set(title='row profile (columns 400-700)', xlabel='marana_dim_1 (px)', ylabel='counts/shot')
    axs[1, j].grid(alpha=0.3)
    for rows, c in (((1050, 1200), 'C0'), ((1200, 1350), 'C1'), ((1350, 1550), 'C2')):
        s = a.sel(marana_dim_1=slice(*rows)).mean('marana_dim_1')
        axs[2, j].plot(s.marana_dim_2, s.values, color=c, lw=1, label=f'rows {rows[0]}-{rows[1]}')
    axs[2, j].set(title='column spectra (mean over rows)', xlabel='marana_dim_2 (px)', ylabel='counts/shot')
    axs[2, j].legend(fontsize=7)
fig.suptitle(f'Friday series A: mean of the first {N} shots - dark {DARK}, rotated by {ANGLE:.3f} deg', fontsize=13)
f = f'{P}/db/plots/series_check/layout_{time.strftime("%Y-%m-%d_%H%M%S")}.png'
fig.savefig(f, dpi=85)
print('saved', f, flush=True)
