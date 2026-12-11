"""KK phase vs Fourier (fringe) phase in 'between' (08.12.).

Runs the cells 1, 2, 3, 6, 7, 8, 9, 12, 13 of the CURRENT 02_analysis.ipynb (full-data mode AN_FULL=1: all shots, pool
runs, nothing published); only KK_OD_REGIONS is set to ['between'] (raw OD, as decided 08.12.). Then one comparison
figure, rows sorted by pressure, 0 mbar first: OD between | KK phase pooled | Fourier phase pooled (cell 9: complex
row sum, unwrapped over the columns with |c| > MASK_FRAC max, delay ramp as set in the cell) + |c| | overlay.
Overlay: each phase shifted by its median inside the window where both exist (the fringe phase has no absolute zero);
nothing else removed. Zoom E_ZOOM. Figures -> db/plots/kk_vs_fourier/<time>/. Run:
    python tools/vsbridge.py run 1_KK_analysis/tests/kk_vs_fourier_between.py --kernel flash --timeout 3600
"""
import json
import os
import re
import time

os.environ['AN_FULL'] = '1'
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython import get_ipython

out = f'{P}/db/plots/kk_vs_fourier/{time.strftime("%Y-%m-%d_%H%M%S")}'
os.makedirs(out, exist_ok=True)
_name = {'v': 'setup'}


def show(*a, **k):
    for i, num in enumerate(plt.get_fignums()):
        plt.figure(num).savefig(f'{out}/{_name["v"]}{"_" + str(i) if i else ""}.png', dpi=90, bbox_inches='tight')
    plt.close('all')


plt.show = show
plt.savefig = lambda *a, **k: None                                     # cell 8 saves its FFT figures: not needed
nb = json.load(open(f'{P}/1_KK_analysis/02_analysis.ipynb'))
src = {i: ''.join(c['source']) for i, c in enumerate(nb['cells'])}

IDX = {c.get('id'): i for i, c in enumerate(nb['cells'])}          # cells by id (indices shift when cells are added)
sh = get_ipython()


def run(code, label):
    _name['v'] = label
    print(f'---- {label}', flush=True)
    r = sh.run_cell(code, store_history=True)
    show()
    if not r.success:
        raise SystemExit(f'FAILED in {label}')


for i in [IDX[k] for k in ('c01', 'c98e5cde', '2464ab70', 'fft2fn', 'fft2show', 'fft2use', 'fpa_bp', 'kk_sel')]:
    run(src[i], f'cell{i:02d}')
_c13 = re.sub(r'KK_OD_REGIONS = \[.*?\]([^\n]*)', "KK_OD_REGIONS = ['between']\\1", src[IDX['kk_od']], count=1, flags=re.S)
run(_c13, 'cell13_kk_between')

CMP = r'''
E_ZOOM = (22.9, 23.3)
line = ec.HE_LINES['1s3p']
rows_ = [(58405, None)] + [(g, v) for g, v in KK_PAIRS]
fig, axs = plt.subplots(len(rows_), 4, figsize=(21, 3.2 * len(rows_)), squeeze=False, layout='constrained',
                        sharex=True)
for ax, (g, v) in zip(axs, rows_):
    d = ph_res[g]
    C = d['c']
    xE = C['photon_energy'].values
    o = np.argsort(xE)
    amp = np.abs(d['pool']); amp = amp / amp.max()
    phF = d['phase_pool']
    title = f'{g} ({"0" if v is None else f"{kk_sums[g].mbar:.0f}"} mbar)'
    if v is not None:
        k = kk[g, 'between']
        E, od, phK, err = k['E'], k['OD_pool'], k['phi_pool'], k['phi_err']
        ax[0].plot(E, od, color='grey', lw=1)
        ax[1].fill_between(E, phK - err, phK + err, color='grey', alpha=0.3, lw=0)
        ax[1].plot(E, phK, color='grey', lw=1)
    ax[2].fill_between(xE[o], 0, amp[o] * np.nanmax(np.abs(phF)) if np.isfinite(phF).any() else 0,
                       color='C2', alpha=0.15, lw=0, label='|c| (scaled)')
    ax[2].plot(xE[o], phF[o], color='C4', lw=1, label='Fourier phase')
    if v is not None:
        w = (xE >= E_ZOOM[0]) & (xE <= E_ZOOM[1]) & np.isfinite(phF)
        if w.any():
            pK = np.interp(xE[w], E, phK)
            ax[3].plot(np.sort(xE[w]), (pK - np.median(pK))[np.argsort(xE[w])], color='grey', lw=1.5, label='KK')
            ax[3].plot(np.sort(xE[w]), (phF[w] - np.median(phF[w]))[np.argsort(xE[w])], color='C4', lw=1.2,
                       label='Fourier')
        ax[3].legend(fontsize=7)
    ax[0].set(title=f'{title}: OD between (raw)', ylabel='OD')
    ax[1].set(title='KK phase, rows pooled', ylabel='rad')
    ax[2].set(title=f'Fourier phase, rows pooled ({d["n_shots"]} shots)', ylabel='rad'); ax[2].legend(fontsize=7)
    ax[3].set(title='overlay (each minus its median in the window)', ylabel='rad')
    for a in ax:
        a.axvline(line, color='r', ls=':', lw=0.8); a.axhline(0, color='grey', lw=0.4)
for a in axs[-1]:
    a.set_xlabel('photon energy (eV)'); a.set_xlim(*E_ZOOM)
for a in axs[0]:
    px_top(a)
fig.suptitle('between: KK (raw OD, 0 mbar 58405) vs Fourier phase of the fringes; all shots, saturated kept', fontsize=12)
plt.show()
'''
run(CMP, 'kk_vs_fourier_between')
print(f'done, figures in {out}', flush=True)
