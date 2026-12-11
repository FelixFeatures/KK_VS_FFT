"""Survey of Fourier filters for the fringe phase in 'between' vs KK (10.12.2026). Local, from
db/fourier_survey/mean_frames_between.npz (tests/fourier_survey_export.py: mean frame of all shots per run).

Coherent sum over shots of a linear filter = filter on the FFT of the mean frame. Same steps as 02: crop to FFT_E_RANGE,
2D Hann, FFT2; filter W(f1, t); c(y, E) = iFFT2(F W) exp(-2 pi i (f1c y + f2c x)) with the side peak f1c = 0.18
cycles/px, t0 = -37 fs (f2c = t0 / kt). Per run C(E) = sum_y c(y, E).
    phase difference  dphi(E) = arg[C_gas(E) conj C_vac(E)]   (0 mbar 58405), per row: arg[c_gas conj c_vac]
    only the arbitrary constant is removed: dphi - arg(sum_E C_gas conj C_vac) (amplitude-weighted); no linear term.
KK references (phi = -1/2 H[OD], zero padded x8, as cell kk_od):
    KK_I : OD_I  = -ln(sum_y I_gas / sum_y I_vac), mean frames, full ROI width, then cut to the window
    KK_sb: OD_sb = -2 ln(|C_gas| / |C_vac|), the filtered fringe amplitude, on the window
Figures -> db/plots/fourier_survey/<time>/. Run (Mac): .venv/bin/python 1_KK_analysis/tests/fourier_filter_survey.py
"""
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
z = np.load(os.path.join(ROOT, 'db/fourier_survey/mean_frames_between.npz'))
OUT = os.path.join(ROOT, 'db/plots/fourier_survey', time.strftime('%Y-%m-%d_%H%M%S'))
os.makedirs(OUT, exist_ok=True)

H_EVFS = 4.135667696
E_WIN = (22.9, 23.35)        # FFT_E_RANGE of 02
F1C, T0 = 0.18, -37.0        # side peak
VAC, SHOW = 58405, 58403     # 0 mbar run; run shown in the map columns
E_LINE = 23.08702
LINE_W = (23.00, 23.20)      # window for the comparison numbers
RUNS = [int(r) for r in z['runs'] if int(r) != VAC]
RUNS = sorted(RUNS, key=lambda r: float(z[f'{r}_mbar']))
E_full = z['E']
cols = np.where((E_full >= E_WIN[0]) & (E_full <= E_WIN[1]))[0]
E = E_full[cols]
n1, n2 = z[f'{VAC}_img'].shape[0], len(cols)
epp = float(np.abs(np.median(np.diff(E))))
kt = H_EVFS / epp                                   # fs per (cycles/px) along the energy axis
f1 = np.fft.fftfreq(n1); t = np.fft.fftfreq(n2) * kt
F1g, Tg = np.meshgrid(f1, t, indexing='ij')
win = np.outer(np.hanning(n1), np.hanning(n2))
demod = np.exp(-2j * np.pi * (F1C * np.arange(n1)[:, None] + (T0 / kt) * np.arange(n2)[None, :]))


def hbox(x, lo, hi):
    """Hann taper over [lo, hi], 0 outside."""
    return np.where((x >= lo) & (x <= hi), 0.5 * (1 - np.cos(2 * np.pi * (x - lo) / (hi - lo))), 0.0)


def f1band(lo, hi):
    return hbox(F1g, lo, hi)


FILTERS = {                                          # name: W(f1, t) on the unshifted FFT grid
    'A  f1 0.15-0.21, all t (visibility setting)': f1band(0.15, 0.21),
    'B  f1 0.17-0.19 (narrow), all t': f1band(0.17, 0.19),
    'C  f1 0.10-0.26 (wide), all t': f1band(0.10, 0.26),
    'D  low-pass: t0 ± 60 fs': f1band(0.15, 0.21) * hbox(Tg, T0 - 60, T0 + 60),
    'E  low-pass: t0 ± 150 fs': f1band(0.15, 0.21) * hbox(Tg, T0 - 150, T0 + 150),
    'F  low-pass: t0 ± 300 fs': f1band(0.15, 0.21) * hbox(Tg, T0 - 300, T0 + 300),
    'G  high-pass: |t - t0| > 60 fs': f1band(0.15, 0.21) * (1 - hbox(Tg, T0 - 60, T0 + 60)),
    'H  one-sided: t > t0 (late)': f1band(0.15, 0.21) * (Tg > T0),
    'I  one-sided: t < t0 (early)': f1band(0.15, 0.21) * (Tg < T0),
    'J  shifted: t0 + 150 ± 60 fs (no carrier)': f1band(0.15, 0.21) * hbox(Tg, T0 + 90, T0 + 210),
}


def kk_phase(od, pad=8):
    n = od.shape[-1]; m = pad * n; s0 = (m - n) // 2
    zz = np.zeros(od.shape[:-1] + (m,)); zz[..., s0:s0 + n] = od
    return -0.5 * np.imag(hilbert(zz, axis=-1))[..., s0:s0 + n]


def uniform_kk(Ex, od):
    """KK on a uniform increasing energy grid, back to Ex."""
    o = np.argsort(Ex); g = np.linspace(Ex.min(), Ex.max(), len(Ex))
    ok = np.isfinite(od[o])
    phi = kk_phase(np.interp(g, Ex[o][ok], od[o][ok]))
    return np.interp(Ex, g, phi)


img = {r: z[f'{r}_img'] for r in [VAC] + RUNS}
mbar = {r: float(z[f'{r}_mbar']) for r in img}
FT = {r: np.fft.fft2(np.nan_to_num(img[r][:, cols]) * win) for r in img}
with np.errstate(divide='ignore', invalid='ignore'):
    KK_I = {r: uniform_kk(E_full, -np.log(img[r].sum(0) / img[VAC].sum(0)))[cols] for r in RUNS}


def demean(phi, w):
    """remove the amplitude-weighted constant (circular mean) from a phase curve."""
    return np.angle(np.exp(1j * phi) * np.exp(-1j * np.angle(np.nansum(w * np.exp(1j * phi)))))


res = {}
for name, W in FILTERS.items():
    c = {r: np.fft.ifft2(FT[r] * W) * demod for r in img}
    C = {r: c[r].sum(0) for r in img}
    for r in RUNS:
        cross = C[r] * np.conj(C[VAC])
        dphi = demean(np.angle(cross), np.abs(cross))
        with np.errstate(divide='ignore', invalid='ignore'):
            kksb = uniform_kk(E, -2 * np.log(np.abs(C[r]) / np.abs(C[VAC])))
        res[name, r] = dict(dphi=dphi, amp=np.abs(cross), kk_sb=demean(kksb, np.abs(cross)),
                            kk_i=demean(KK_I[r], np.abs(cross)),
                            map=np.angle(c[r] * np.conj(c[VAC])), mapamp=np.abs(c[r] * np.conj(c[VAC])))

# ---- figure per group of filters
names = list(FILTERS)
lw = (E >= LINE_W[0]) & (E <= LINE_W[1])
cm = plt.get_cmap('viridis')
rcol = {r: cm(i / max(1, len(RUNS) - 1)) for i, r in enumerate(RUNS)}
Fsh = np.fft.fftshift(np.abs(FT[SHOW])); f1s = np.fft.fftshift(f1); ts = np.fft.fftshift(t)
for part, chunk in ((1, names[:5]), (2, names[5:])):
    fig, axs = plt.subplots(len(chunk), 4, figsize=(24, 4.0 * len(chunk)), layout='constrained',
                            gridspec_kw=dict(width_ratios=[1, 1.2, 1.2, 1.2]))
    for ax, name in zip(axs, chunk):
        W = np.fft.fftshift(FILTERS[name])
        ax[0].pcolormesh(ts, f1s, np.log10(Fsh / Fsh.max()), cmap='viridis', vmin=-4, vmax=0, shading='nearest')
        ax[0].contour(ts, f1s, W, levels=[0.5], colors='#E07B24', linewidths=1.5)
        ax[0].set(xlim=(-500, 500), ylim=(-0.05, 0.5), ylabel='f1 (cycles/px)', title=name)
        q = res[name, SHOW]
        a = q['mapamp'] / np.nanpercentile(q['mapamp'], 99)
        rgba = plt.get_cmap('twilight_shifted')((q['map'] + np.pi) / (2 * np.pi))
        rgba[..., 3] = np.clip(a, 0, 1)
        ax[1].imshow(rgba, origin='lower', aspect='auto', extent=[E[0], E[-1], 0, n1])
        ax[1].set(title=f'Δφ(y, E) {SHOW} ({mbar[SHOW]:.0f} mbar) − {VAC}, opacity ~ amplitude', ylabel='row')
        for r in RUNS:
            ax[2].plot(E, res[name, r]['dphi'], color=rcol[r], lw=1, label=f'{r} ({mbar[r]:.0f} mbar)')
        ax[2].set(title='Δφ(E), rows summed (constant removed)', ylim=(-np.pi, np.pi), ylabel='rad')
        ax[3].plot(E, q['dphi'], 'k', lw=1.6, label='Fourier Δφ')
        ax[3].plot(E, q['kk_sb'], color='#E07B24', lw=1.2, label='KK of the fringe amplitude (KK_sb)')
        ax[3].plot(E, q['kk_i'], color='#17A2B8', lw=1.2, label='KK of the intensity OD (KK_I)')
        ax[3].fill_between(E, -np.pi, -np.pi + 0.8 * q['amp'] / q['amp'].max(), color='0.85', lw=0, label='|C_gas C_vac|')
        ax[3].set(title=f'{SHOW}: Fourier vs KK (each constant removed)', ylim=(-np.pi, np.pi))
        for a_ in ax[1:]:
            a_.axvline(E_LINE, color='r', ls=':', lw=0.8)
        for a_ in ax[2:]:
            a_.axhline(0, color='0.6', lw=0.5); a_.set_xlim(E_WIN)
        if name == chunk[0]:
            ax[2].legend(fontsize=7, ncol=2); ax[3].legend(fontsize=7)
    for a_ in axs[-1, 1:]:
        a_.set_xlabel('photon energy (eV)')
    axs[-1, 0].set_xlabel('t (fs)')
    fig.suptitle(f"Fourier filter survey ({part}/2), region 'between', {E_WIN} eV, side peak f1 = {F1C}, t0 = {T0} fs; "
                 f"left: |FFT| of {SHOW} with the filter (orange, 50 % contour)", fontsize=13)
    fig.savefig(f'{OUT}/survey_{part}.png', dpi=80, bbox_inches='tight')
    plt.close(fig)

# ---- summary: rms distance to KK_sb and KK_I (+ and − sign) in the line window, per filter and run
def rms(a, b, w):
    d = np.angle(np.exp(1j * (a - b)))
    return float(np.sqrt(np.sum(w * d ** 2) / np.sum(w)))


fig, axs = plt.subplots(1, 4, figsize=(24, 5.5), layout='constrained')
for ax, (ref, sgn) in zip(axs, (('kk_sb', 1), ('kk_sb', -1), ('kk_i', 1), ('kk_i', -1))):
    M = np.array([[rms(res[n, r]['dphi'][lw], sgn * res[n, r][ref][lw], res[n, r]['amp'][lw]) for r in RUNS]
                  for n in names])
    im = ax.imshow(M, cmap='magma_r', vmin=0, vmax=1.5, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7,
                    color='w' if M[i, j] > 0.9 else 'k')
    ax.set_xticks(range(len(RUNS))); ax.set_xticklabels([f'{r}\n{mbar[r]:.0f} mbar' for r in RUNS], fontsize=7)
    ax.set_yticks(range(len(names))); ax.set_yticklabels([n[:28] for n in names] if ax is axs[0] else [], fontsize=8)
    ax.set_title(f"rms(Δφ − {'+' if sgn > 0 else '−'}{ref.upper().replace('_', ' ')}) in {LINE_W} eV (rad)", fontsize=10)
fig.colorbar(im, ax=axs, label='rms difference (rad), amplitude-weighted')
fig.suptitle('Which filter makes the Fourier phase agree with KK? (lower = closer; both signs, the Fourier sign '
             'convention is not fixed yet)', fontsize=12)
fig.savefig(f'{OUT}/survey_summary.png', dpi=90, bbox_inches='tight')
plt.close(fig)
print('->', OUT)
