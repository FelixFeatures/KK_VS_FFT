"""Survey: which sample+ref (interferometry) runs show fringes, and how stable are they from shot to shot.

Per run: 4 blocks of 10 consecutive shots (10/35/60/85 % into the run, cheap: few dask chunks), dark subtracted
(58173: Thursday, 12-bit mode), box around the lit part of the chip (unrotated raw chip), Hann window, 2D FFT.
  P_inc = sum over shots |F|^2          incoherent: sidebands survive even if the fringe phase jumps
  P_coh = |sum over shots F|^2          coherent:   sidebands only if the fringes stay put
Fringe score: P_inc / median of P_inc on the ring of the same |f| (|f| > F_MIN, away from the envelope at f = 0);
the sideband is the maximum. stability = P_coh / (N x P_inc) at the sideband (1: same phase every shot, 1/N: random).
Writes db/fringe_survey.csv and db/plots/fringe_survey/<run>.png.
"""
import os, sys, time
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis')
sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import numpy as np
import pandas as pd
from scipy import ndimage
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import runtable, marana, paths
from fab.magic import config, beamtime, fl26tas  # noqa

rt = runtable.load()
RUNS = [58200, 58202, 58203, 58204, 58206, 58207, 58208, 58210, 58211, 58212, 58213, 58214, 58217, 58218, 58219,
        58220, 58221, 58222, 58225, 58226, 58229, 58241, 58242]
DARK = 58173
ANGLE = 80.5            # Thursday, approximate: only used to express the sideband in the rotated frame
F_MIN = 0.012           # cycles/px: below = SASE envelope / beam profile
OUT = paths.DB / 'plots' / 'fringe_survey'
OUT.mkdir(parents=True, exist_ok=True)

bg = marana.mean_frame(DARK).values.astype('float32')
rows = []
for run in RUNS:
    t0 = time.time()
    try:
        raw = fl26tas.marana.load(daq_run=run)
    except Exception as e:                                              # noqa
        print(run, 'load failed', type(e).__name__, e, flush=True); continue
    n = raw.sizes['train_id']
    idx = np.concatenate([np.arange(int(f * n), int(f * n) + 10) for f in (0.1, 0.35, 0.6, 0.85)])
    idx = idx[idx < n]
    rawv = raw.isel(train_id=idx).values
    sat = float(np.nanmax(rawv))                                        # raw max (saturation check by eye)
    shots = np.nan_to_num(rawv.astype('float32') - bg)
    del rawv

    mean = shots.mean(0)
    sm = ndimage.gaussian_filter(mean, 8)
    lit = sm > 0.1 * np.percentile(sm, 99.9)
    r1, r2 = np.where(lit.any(1))[0], np.where(lit.any(0))[0]
    if len(r1) < 16 or len(r2) < 16:
        print(run, 'no signal', flush=True); continue
    b1, b2 = slice(max(r1[0] - 10, 0), r1[-1] + 11), slice(max(r2[0] - 10, 0), r2[-1] + 11)
    box = shots[:, b1, b2]
    n1, n2 = box.shape[1:]
    win = np.outer(np.hanning(n1), np.hanning(n2)).astype('float32')
    box = (box - (box * win).sum((1, 2), keepdims=True) / win.sum()) * win
    F = np.fft.fftshift(np.fft.fft2(box), axes=(1, 2))
    p_inc = (np.abs(F) ** 2).sum(0)
    p_coh = np.abs(F.sum(0)) ** 2
    f1 = np.fft.fftshift(np.fft.fftfreq(n1)); f2 = np.fft.fftshift(np.fft.fftfreq(n2))
    FR = np.hypot(*np.meshgrid(f1, f2, indexing='ij'))
    ring = np.digitize(FR, np.arange(0, 0.75, 0.004))
    med = ndimage.median(p_inc, labels=ring, index=np.arange(ring.max() + 1))
    ratio = p_inc / np.maximum(med[ring], 1e-30)
    use = (FR > F_MIN) & (FR < 0.4) & (f1[:, None] >= 0)               # one half plane (P is symmetric)
    k = np.unravel_index(np.argmax(np.where(use, ratio, 0)), ratio.shape)
    fv = np.array([f1[k[0]], f2[k[1]]])
    fr = marana._rot_matrix(-ANGLE) @ fv                                # direction in the rotated frame (approx.)
    stab = float(p_coh[k] / (len(idx) * p_inc[k]))
    row = dict(run=run, p_mbar=rt.loc[run, 'pressure_measured_mbar'], E_nom=rt.loc[run, 'photonE_nominal_eV'],
               type=rt.loc[run, 'type'], n_trains=n, box=f'{b1.start}:{b1.stop},{b2.start}:{b2.stop}',
               signal_max=float(sm.max()), raw_max=sat, f1=fv[0], f2=fv[1], period_px=1 / np.hypot(*fv),
               f_rot_1=fr[0], f_rot_2=fr[1], score=float(ratio[k]), stability=stab)
    rows.append(row)
    print(' '.join(f'{k_}={v:.4g}' if isinstance(v, float) else f'{k_}={v}' for k_, v in row.items()),
          f'[{time.time() - t0:.0f} s]', flush=True)

    fig, ax = plt.subplots(1, 4, figsize=(22, 5), layout='constrained')
    ax[0].imshow(mean[b1, b2], origin='lower', cmap='nipy_spectral', aspect='auto',
                 vmin=0, vmax=np.percentile(mean[b1, b2], 99.8))
    ax[0].set_title(f'mean of {len(idx)} shots (raw chip, box {row["box"]})')
    ax[1].imshow(shots[len(idx) // 2][b1, b2], origin='lower', cmap='nipy_spectral', aspect='auto',
                 vmin=0, vmax=np.percentile(shots[len(idx) // 2][b1, b2], 99.8))
    ax[1].set_title(f'single shot (train index {idx[len(idx) // 2]})')
    ext = [f2[0], f2[-1], f1[0], f1[-1]]
    for a, img, tt in [(ax[2], np.log10(p_inc + 1e-9 * p_inc.max()), 'log10 P_inc (sum |F|^2)'),
                       (ax[3], np.log10(ratio + 1e-3), 'log10 P_inc / ring median')]:
        lo, hi = np.percentile(img, [50, 99.99])
        a.imshow(img, origin='lower', extent=ext, aspect='auto', cmap='magma', vmin=lo, vmax=hi)
        a.set(xlim=(-0.25, 0.25), ylim=(-0.25, 0.25), xlabel='f along raw dim_2', ylabel='f along raw dim_1', title=tt)
        a.plot([fv[1], -fv[1]], [fv[0], -fv[0]], 'c+', ms=14)
    fig.suptitle(f'run {run}: {row["type"]} {row["p_mbar"]:.0f} mbar, {row["E_nom"]:.2f} eV nominal;  sideband '
                 f'period {row["period_px"]:.1f} px, score {row["score"]:.1f}, stability {stab:.2f}')
    fig.savefig(OUT / f'{run}.png', dpi=60); plt.close(fig)

df = pd.DataFrame(rows)
df.to_csv(paths.DB / 'fringe_survey.csv', index=False)
print(df.round(4).to_string(index=False))
