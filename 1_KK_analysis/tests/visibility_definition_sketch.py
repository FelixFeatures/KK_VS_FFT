"""Sketch of the fringe-visibility definition for the deck (10.12.2026): Gaussian beam profile with fringes
(V = 0.1, f1 = 0.18 cycles/px), photon noise; V = 2|sum c+1| / sum c0 vs counts per shot. Pure simulation, no data.
Run (Mac, repo root): .venv/bin/python 1_KK_analysis/tests/visibility_definition_sketch.py
-> Plots/kk1012_visibility_definition.png
"""
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'Plots', 'kk1012_visibility_definition.png')
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
rng = np.random.default_rng(1)
N, f1, V, sig, PHI = 100, 0.18, 0.1, 18.0, 0.6
y = np.arange(N); fr = np.fft.fftfreq(N); fs = np.fft.fftshift(fr)
env = np.exp(-0.5 * ((y - 50) / sig) ** 2)
W = 0.12
han = lambda f, c: np.where(np.abs(f - c) <= W / 2, 0.5 * (1 + np.cos(2 * np.pi * (f - c) / W)), 0)
W0, W1 = han(fr, 0), han(fr, f1)
demod = np.exp(-2j * np.pi * f1 * y)
truth = lambda pk, v, phi: pk * env * (1 + v * np.cos(2 * np.pi * f1 * y + phi))
def parts(I):
    F = np.fft.fft(I)
    return np.real(np.fft.ifft(F * W0)), np.fft.ifft(F * W1) * demod
C0, C1 = '#17A2B8', '#E07B24'
fig = plt.figure(figsize=(16, 11), layout='constrained')
gs = fig.add_gridspec(3, 3, height_ratios=[1, 0.85, 1.15])
for i, pk in enumerate([1000, 100, 10]):
    I = rng.poisson(truth(pk, V, PHI)).astype(float); c0, c1 = parts(I)
    a = fig.add_subplot(gs[0, i])
    a.plot(y, I, 'k.', ms=3, label='one shot $I(y)$ (photon noise)')
    a.plot(y, truth(pk, V, PHI), 'tab:green', lw=0.8, label='truth, $V$ = 0.1')
    a.plot(y, c0, color=C0, lw=1.8, label='$c_0(y)$')
    a.plot(y, c0 + 2 * np.abs(c1), color=C1, lw=1.1, ls='--', label=r'$c_0 \pm 2|c_{+1}|$')
    a.plot(y, c0 - 2 * np.abs(c1), color=C1, lw=1.1, ls='--')
    a.set(title=f'one shot, {pk} counts at the peak', xlabel='$y$: row (px)', ylabel='counts')
    if i == 0: a.legend(fontsize=8)
    b = fig.add_subplot(gs[1, i])
    b.semilogy(fs, np.fft.fftshift(np.abs(np.fft.fft(I))), 'k-', lw=0.8, label=r'$|F(f)|$')
    b.axvspan(-W / 2, W / 2, color=C0, alpha=0.3, lw=0, label=r'$W_0$ $\rightarrow$ $c_0$')
    b.axvspan(f1 - W / 2, f1 + W / 2, color=C1, alpha=0.3, lw=0, label=r'$W_{+1}$ $\rightarrow$ $c_{+1}$')
    b.set(xlabel='$f$ (cycles/px)', ylabel='$|F|$', title='its Fourier transform $F$ and the two windows')
    if i == 0: b.legend(fontsize=8, loc='upper left')
levels = np.logspace(0, 3.5, 15)
keys = ('inc', 'coh', 'coh_j', 'inc0')
res = {k: [] for k in keys}
for pk in levels:
    s0 = dict.fromkeys(keys, 0.0); s1 = dict.fromkeys(keys, 0j)
    for _ in range(2000):
        for grp, phi, v in (('stable', PHI, V), ('jitter', PHI + rng.normal(0, 1.0), V), ('none', PHI, 0.0)):
            c0, c1 = parts(rng.poisson(truth(pk, v, phi)).astype(float))
            if grp == 'stable':
                s0['inc'] += c0.sum(); s1['inc'] += np.abs(c1).sum(); s0['coh'] += c0.sum(); s1['coh'] += c1.sum()
            elif grp == 'jitter':
                s0['coh_j'] += c0.sum(); s1['coh_j'] += c1.sum()
            else:
                s0['inc0'] += c0.sum(); s1['inc0'] += np.abs(c1).sum()
    for k in keys:
        res[k].append(2 * abs(s1[k]) / s0[k])
t = fig.add_subplot(gs[2, 0]); t.axis('off')
rows = [
    (0.97, 'Definition', dict(fontsize=14, weight='bold', color='#1E2761')),
    (0.86, r'$F(f) = \mathrm{FFT}_y\,[\,I(y)\,]$', dict(fontsize=13)),
    (0.78, 'one shot, Fourier transform along the rows $y$', dict(fontsize=10, color='0.35')),
    (0.69, r'$c_0(y) = \mathrm{iFFT}\,[\,F \cdot W_0\,]$', dict(fontsize=13)),
    (0.61, '$W_0$: window around $f = 0$', dict(fontsize=10, color='0.35')),
    (0.52, r'$c_{+1}(y) = \mathrm{iFFT}\,[\,F \cdot W_{+1}\,]\; e^{-2\pi i f_1 y}$', dict(fontsize=13)),
    (0.44, '$W_{+1}$: same window, around $f_1$', dict(fontsize=10, color='0.35')),
    (0.34, r'$V = 2\,|\,\Sigma_{\mathrm{shots},\,y}\; c_{+1}\,| \;/\; \Sigma_{\mathrm{shots},\,y}\; c_0$',
     dict(fontsize=15, color='k', bbox=dict(boxstyle='round', fc='#F3F5FA', ec='#1E2761'))),
    (0.22, r'check: $I = I_0\,[1 + V\cos(2\pi f_1 y + \varphi)]$ gives $c_0 = I_0$, $|c_{+1}| = I_0 V/2$',
     dict(fontsize=10.5)),
    (0.12, 'data: one energy column $E$ at a time; $y$ = rows of "between";\n'
           'shots = one pressure bin; $f_1$ = 0.18 cycles/px', dict(fontsize=10, color='0.35')),
]
for yy, s, kw in rows:
    t.text(0.0, yy, s, va='top', transform=t.transAxes, **kw)
a = fig.add_subplot(gs[2, 1:])
st = [('coh', 'k', '-', r'$V = 2|\sum c_{+1}|\,/\,\sum c_0$  (the definition)'),
      ('coh_j', 'k', ':', r'the same, fringe phase jitter $\sigma$ = 1 rad from shot to shot'),
      ('inc', C1, '-', r'$2\sum|c_{+1}|\,/\,\sum c_0$  (|.| per shot: not used, biased by noise)'),
      ('inc0', '0.5', '--', r'$2\sum|c_{+1}|\,/\,\sum c_0$ with NO fringes ($V$ = 0): its noise floor')]
for k, c, ls, lab in st:
    a.semilogx(levels, res[k], color=c, ls=ls, marker='o', ms=3, label=lab)
a.axhline(V, color='tab:green', lw=1, label='true $V$ = 0.1')
a.set(xlabel='counts at the peak of the profile per shot (photon noise)', ylabel='measured $V$', ylim=(0, 0.35),
      title='what the definition gives vs noise (2000 shots per point)')
a.legend(fontsize=9, loc='upper right')
fig.suptitle('Fringe visibility: definition, tested on a Gaussian beam profile with fringes ($V$ = 0.1, '
             '$f_1$ = 0.18 cycles/px)', fontsize=14, color='#1E2761')
fig.savefig(OUT, dpi=110)
