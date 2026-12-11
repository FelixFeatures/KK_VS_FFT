"""Local plots of db/visibility_p/<run>.npz (tests/visibility_pressure.py), 10.12.2026.

V per 0.1 mbar bin: coherent V = 2 |sum c_+1| / sum c_0 (deck slide 13), and per-"shot" |.| V_k = 2 sum|c_+1| / sum c_0
for k = 1..5 averaged shots. Scalar per bin over an energy window: sums over the columns E of the window
(coherent: |S1| per column, then summed). Figures -> db/plots/visibility_p/<time>/.
Run (Mac): .venv/bin/python 1_KK_analysis/tests/visibility_pressure_plots.py
"""
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, 'db/visibility_p')
OUT = os.path.join(ROOT, 'db/plots/visibility_p', time.strftime('%Y-%m-%d_%H%M%S'))
os.makedirs(OUT, exist_ok=True)
RUNS = [58405, 58404, 58403, 58400, 58401, 58402, 58414, 58415]
KS = (1, 2, 3, 4, 5)
E_LINE = 23.08702
WIN = {'line 23.00-23.20 eV': [(23.00, 23.20)], 'off line 22.90-22.98 + 23.25-23.35 eV': [(22.90, 22.98), (23.25, 23.35)]}
ZOOM = (22.9, 23.35)
z = {r: np.load(f'{SRC}/{r}.npz') for r in RUNS}
E = z[RUNS[0]]['E']
kc = plt.get_cmap('plasma')
KCOL = {k: kc(0.1 + 0.18 * (k - 1)) for k in KS}


def mask(w):
    m = np.zeros(len(E), bool)
    for a, b in w:
        m |= (E >= a) & (E <= b)
    return m


def scal(S0, X, m, coh):
    """2 sum_E (|X| if coh else X) / sum_E S0 over the columns m; S0, X: (..., E)."""
    num = np.abs(X[..., m]).sum(-1) if coh else X[..., m].real.sum(-1)
    return 2 * num / S0[..., m].sum(-1)


fig, axs = plt.subplots(1, 2, figsize=(17, 6.5), layout='constrained', sharey=True)
for ax, (wl, w) in zip(axs, WIN.items()):
    m = mask(w)
    for k in KS:
        P, Vb, Pr, Vr = [], [], [], []
        for r in RUNS:
            q = z[r]
            S0, A1 = q[f'k{k}_S0'], q[f'k{k}_A1']
            P += list(q[f'k{k}_p'] + 0.05); Vb += list(scal(S0, A1, m, False))
            Pr.append(np.sum(q[f'k{k}_p'] * q[f'k{k}_n']) / q[f'k{k}_n'].sum() + 0.05)
            Vr.append(scal(S0.sum(0), A1.sum(0), m, False))
        ax.scatter(P, Vb, s=4, color=KCOL[k], alpha=0.25, lw=0)
        ax.plot(Pr, Vr, 'o-', color=KCOL[k], ms=6, label=f'k = {k}: 2 Σ|c₊₁| / Σ c₀  ({k} shot{"s" if k > 1 else ""} averaged, then |.|)')
    P, Vb, Pr, Vr = [], [], [], []
    for r in RUNS:
        q = z[r]
        S0, S1 = q['k1_S0'], q['k1_S1']
        P += list(q['k1_p'] + 0.05); Vb += list(scal(S0, S1, m, True))
        Pr.append(np.sum(q['k1_p'] * q['k1_n']) / q['k1_n'].sum() + 0.05)
        Vr.append(scal(S0.sum(0), S1.sum(0), m, True))
    ax.scatter(P, Vb, s=5, color='k', alpha=0.3, lw=0)
    ax.plot(Pr, Vr, 's-', color='k', ms=7, lw=2, label='coherent V = 2 |Σ c₊₁| / Σ c₀ (definition, independent of k)')
    ax.set(xscale='symlog', xlabel='measured pressure (mbar); 0 mbar run reads ≈ −0.6', title=wl)
    ax.set_xlim(-1.5, 600); ax.set_ylim(0, 0.3)
    ax.grid(alpha=0.3)
axs[0].set_ylabel('fringe visibility, region between')
axs[0].legend(fontsize=8, loc='upper left')
fig.suptitle('Fringe visibility vs pressure: big markers = whole run, small dots = 0.1 mbar bins; '
             'W₊₁ at f₁ = 0.18 cycles/px, width 0.06, no window along time', fontsize=11)
fig.savefig(f'{OUT}/visibility_vs_pressure.png', dpi=100, bbox_inches='tight')
plt.close(fig)

# maps: V(E) for every bin of every run, stacked by pressure (like the KK-vs-pressure plot)
zm = (E >= ZOOM[0]) & (E <= ZOOM[1])
o = np.argsort(E)
panels = [('coherent V = 2|Σc₊₁|/Σc₀', 'k1', True), ('k = 1: 2Σ|c₊₁|/Σc₀', 'k1', False),
          ('k = 5: 2Σ|c₊₁|/Σc₀', 'k5', False)]
fig, axs = plt.subplots(1, 3, figsize=(21, 9), layout='constrained', sharey=False)
for ax, (tl, kk, coh) in zip(axs, panels):
    rows, starts, labs = [], [], []
    for r in RUNS:
        q = z[r]
        k_ = np.argsort(q[f'{kk}_p'])
        starts.append(len(rows)); labs.append(f'{r}: {q[f"{kk}_p"][k_[0]]:.1f} mbar')
        X = q[f'{kk}_S1'] if coh else q[f'{kk}_A1']
        with np.errstate(divide='ignore', invalid='ignore'):
            V = 2 * (np.abs(X) if coh else X.real) / q[f'{kk}_S0']
        rows += list(V[k_])
    R = np.array(rows)[:, o]
    Eo = E[o]
    im = ax.pcolormesh(Eo, np.arange(len(R)), R, cmap='viridis', vmin=0, vmax=0.25, shading='nearest')
    fig.colorbar(im, ax=ax, label='V')
    for s in starts[1:]:
        ax.axhline(s - 0.5, color='w', lw=0.8)
    ax.set_yticks(starts); ax.set_yticklabels(labs, fontsize=8)
    ax.axvline(E_LINE, color='r', ls=':', lw=0.8)
    ax.set(xlim=ZOOM, xlabel='photon energy (eV)', title=tl)
axs[0].set_ylabel('0.1 mbar bins sorted by pressure (one block per run)')
fig.suptitle("fringe visibility V(E) per 0.1 mbar bin, region 'between'", fontsize=12)
fig.savefig(f'{OUT}/visibility_maps.png', dpi=90, bbox_inches='tight')
plt.close(fig)
for r in RUNS:
    q = z[r]
    print(r, 'left over per k', [int(q[f'k{k}_left']) for k in KS], 'used', int(q['n_used']))
print('->', OUT)
