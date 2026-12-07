"""Explainer figure: which real-space structure of the Marana 'region between' makes which feature in the 2D FFT.

Synthetic frames with the geometry of run 58405 (ROI 100 x 550 px, dim_1 = space, dim_2 = energy, 3.93 meV/px),
built up one ingredient per row; left: frame, right: log10 |FFT|^2 (same processing as the notebook: Hann window,
fftshift). Writes Plots/fft_explainer.png. Run locally: python tools/fft_explainer.py
"""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

N1, N2 = 100, 550                 # rows (dim_1, space), columns (dim_2, energy)
MEV_PX = 3.93                     # meV per px along dim_2
FS = 4135.67 / MEV_PX             # fs per (cycle/px): t = f2 * h / (dE/dpx)
F1, F2 = 0.18, -0.03              # fringe carrier: 5.5 px period along dim_1, tilt -> delay
y, x = np.mgrid[0:N1, 0:N2].astype(float)
rng = np.random.default_rng(1)

spec = np.exp(-0.5 * ((x - 380) / 22) ** 2)                       # FEL spectrum (FWHM ~ 50 px ~ 0.2 eV)
waist = 1 + ((y - 50) / 45) ** 2                                  # hourglass: tails of both lobes in the gap
env = spec * waist
phase = 2 * np.pi * (F1 * y + F2 * (x - 380))                      # tilted fringes
fr_sin = 1 + 0.5 * np.cos(phase)                                  # two-beam interference: pure cosine
fr_sharp = 1 + 0.5 * np.cos(phase) + 0.25 * np.cos(2 * phase) + 0.12 * np.cos(3 * phase)  # not a pure cosine
line = 0.5 * np.exp(-0.5 * ((x - 368) / 3) ** 2) * waist          # narrow spectral feature (1s3p, 12 px below peak)

rows = [
    ('1) smooth envelope (spectrum x hourglass)',
     env, 'only a peak at 0: slow variations = low frequencies'),
    ('2) + two-beam fringes, period 5.5 px, tilted',
     env * fr_sin, 'pair of sidebands at +-(f2, f1) = +-(-0.03, 0.18):\n'
                   'f1 = 1 / fringe period, f2 = tilt = delay t = f2 x %.0f fs' % FS),
    ('3) fringes not a pure cosine (more beams, mesh, saturation)',
     env * fr_sharp, 'harmonics 2f, 3f on one line through 0 (same tilt);\n'
                     '3f1 = 0.54 > 0.5 folds to 0.54 - 1 = -0.46 (alias)'),
    ('4) + narrow spectral line (gas, 1s3p)',
     env * fr_sharp + line * fr_sin, 'narrow in energy = long in time:\nthe peaks carrying it (here 0 and +-1)\ngrow a tail along f2 (the time axis)'),
]

fig, ax = plt.subplots(len(rows), 2, figsize=(16, 3.3 * len(rows)), gridspec_kw=dict(width_ratios=[1.3, 1]))
win = np.outer(np.hanning(N1), np.hanning(N2))
f1 = np.fft.fftshift(np.fft.fftfreq(N1)); f2 = np.fft.fftshift(np.fft.fftfreq(N2))
for i, (title, img, note) in enumerate(rows):
    img = img + 0.01 * rng.standard_normal(img.shape)
    ax[i, 0].imshow(img, origin='lower', aspect='auto', cmap='nipy_spectral')
    ax[i, 0].set(title=title, xlabel='dim_2 (energy, px)', ylabel='dim_1 (space, px)')
    P = np.abs(np.fft.fftshift(np.fft.fft2((img - (img * win).sum() / win.sum()) * win))) ** 2
    L = np.log10(P + P.max() * 1e-9)
    ax[i, 1].imshow(L, origin='lower', aspect='auto', cmap='nipy_spectral', vmin=np.percentile(L, 60),
                    vmax=L.max(), extent=[f2[0], f2[-1], f1[0], f1[-1]])
    ax[i, 1].axhline(0, color='w', lw=0.4); ax[i, 1].axvline(0, color='w', lw=0.4)
    ax[i, 1].set(title='log10 |FFT|^2', xlabel=f'f2 (cycles/px) -> time = f2 x {FS:.0f} fs', ylabel='f1 (cycles/px)')
    ax[i, 1].text(1.02, 0.5, note, transform=ax[i, 1].transAxes, va='center', fontsize=10)
fig.suptitle('What makes which structure in the 2D FFT (synthetic, geometry of 58405 region between)', fontsize=13)
fig.tight_layout(rect=(0, 0, 0.82, 0.97))
out = Path(__file__).resolve().parents[1] / 'Plots' / 'fft_explainer.png'
fig.savefig(out, dpi=90); print(out)
