"""Layout of the Sunday 1s2p series (08.12.): mean frames (first 2000 shots; 0 mbar: all) of 58411 (0 mbar), 58406 (2),
58407 (10), 58408 (25), 58409 (52), 58410 (98 mbar) - dark 58412, rotated by the Sunday angle (plan1); log maps with photon energy (plan1,
extrapolated) on top, row profiles, column spectra per row band. Figure -> db/plots/series_check/sun1s2p_<time>.png.
    python tools/vsbridge.py run 1_KK_analysis/tests/sunday_1s2p_layout.py --kernel flash --timeout 3600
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
import energy_cal as ec

S0, CAL = ec.load_setup('plan1')
ANGLE, DARK = S0['angle'], 58412
RUNS = [(58411, 0, None), (58406, 2, 2000), (58407, 10, 2000), (58408, 25, 2000), (58409, 52, 2000),
        (58410, 98, 2000)]
R1, R2 = (1000, 1800), (150, 1250)
bg = marana.mean_frame(DARK)
imgs = {}
for r, p, n in RUNS:
    m = marana.mean_frame(r, n_trains=n)
    imgs[r] = marana.straighten(m - bg, ANGLE, mode='rotate').compute().isel(
        marana_dim_1=slice(*R1), marana_dim_2=slice(*R2))
fig, axs = plt.subplots(3, len(RUNS), figsize=(4.6 * len(RUNS), 13), layout='constrained',
                        gridspec_kw=dict(height_ratios=[2.2, 1, 1]))
bands = ((1100, 1320), (1320, 1500), (1500, 1650))
for j, (r, p, n) in enumerate(RUNS):
    a = imgs[r]
    v = np.log10(np.clip(a.values, 1, None))
    im = axs[0, j].imshow(v, origin='lower', aspect='auto', cmap='viridis', vmin=0, vmax=np.nanpercentile(v, 99.8),
                          extent=[R2[0], R2[1], R1[0], R1[1]])
    axs[0, j].set(title=f'{r} ({p} mbar): log10 counts/shot', xlabel='marana_dim_2 (px)', ylabel='marana_dim_1 (px)')
    for y in range(R1[0], R1[1], 50):
        axs[0, j].axhline(y, color='w', lw=0.3, alpha=0.4)
    px2 = ec.pixel(CAL, ec.HE_LINES['1s2p'])
    for k in range(2):
        axs[k * 2, j].axvline(px2, color='r', ls=':', lw=0.9)
    with np.errstate(divide='ignore', invalid='ignore'):
        sec = axs[0, j].secondary_xaxis('top', functions=(lambda x: ec.energy(CAL, x), lambda e: ec.pixel(CAL, e)))
    sec.set_xlabel('photon energy (eV), plan1 extrapolated')
    fig.colorbar(im, ax=axs[0, j])
    prof = a.sel(marana_dim_2=slice(400, 750)).mean('marana_dim_2')
    axs[1, j].semilogy(prof.marana_dim_1, np.clip(prof.values, 0.1, None), 'k', lw=1)
    axs[1, j].set(title='row profile (columns 400-750)', xlabel='marana_dim_1 (px)', ylabel='counts/shot')
    axs[1, j].grid(alpha=0.3)
    for rows, c in zip(bands, ('C1', 'grey', 'C9')):
        s = a.sel(marana_dim_1=slice(*rows)).mean('marana_dim_1')
        axs[2, j].semilogy(s.marana_dim_2, np.clip(s.values, 0.1, None), color=c, lw=1, label=f'rows {rows[0]}-{rows[1]}')
    axs[2, j].set(title='column spectra (mean over rows), red: 1s2p', xlabel='marana_dim_2 (px)', ylabel='counts/shot')
    axs[2, j].legend(fontsize=7)
fig.suptitle(f'Sunday 1s2p series: mean frames - dark {DARK}, rotated by {ANGLE:.3f} deg (plan1)', fontsize=13)
f = f'{P}/db/plots/series_check/sun1s2p_{time.strftime("%Y-%m-%d_%H%M%S")}.png'
fig.savefig(f, dpi=85)
print('saved', f, 'px of 1s2p (plan1):', round(float(px2), 1), flush=True)
