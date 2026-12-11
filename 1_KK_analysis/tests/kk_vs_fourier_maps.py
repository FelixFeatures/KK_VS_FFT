"""MAPS of 'between' (08.12.): OD | KK phase | Fourier phase | |c|, per row, rows sorted by pressure (0 mbar first). KK phase:
twilight_shifted with the limits of cell 13 (0 = white); Fourier phase: twilight -pi..pi. Full ROI and zoom.

Runs the cells 1, 2, 3, 6, 7, 8, 9, 12, 13 of the CURRENT 02_analysis.ipynb (full-data mode AN_FULL=1: all shots, pool
runs, nothing published); only KK_OD_REGIONS is set to ['between'] (raw OD, as decided 08.12.). Then one comparison
figure, rows sorted by pressure, 0 mbar first: OD between | KK phase pooled | Fourier phase pooled (cell 9: complex
row sum, unwrapped over the columns with |c| > MASK_FRAC max, delay ramp as set in the cell) + |c| | overlay.
Overlay: each phase shifted by its median inside the window where both exist (the fringe phase has no absolute zero);
nothing else removed. Zoom E_ZOOM. Figures -> db/plots/kk_vs_fourier/<time>/. Run:
    python tools/vsbridge.py run 1_KK_analysis/tests/kk_vs_fourier_maps.py --kernel flash --timeout 3600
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

out = f'{P}/db/plots/kk_vs_fourier_maps/{time.strftime("%Y-%m-%d_%H%M%S")}'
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
line = ec.HE_LINES['1s3p']
for E_ZOOM in [None, (22.8, 23.4)]:          # None: full ROI (as cell 13), then the zoom
    _name['v'] = 'maps_between_' + ('full' if E_ZOOM is None else 'zoom')
    rows_ = [(58405, None)] + [(g, v) for g, v in KK_PAIRS]
    fig, axs = plt.subplots(len(rows_), 4, figsize=(21, 3.0 * len(rows_)), squeeze=False, layout='constrained',
                            sharex=True, sharey=True)
    for ax, (g, v) in zip(axs, rows_):
        d = ph_res[g]
        C, ok = d['c'], d['valid']
        y = C[C.dims[0]].values
        xE = C['photon_energy'].values
        ph = np.where(ok.values, np.angle(C.values), np.nan)
        im2 = ax[2].pcolormesh(xE, y, ph, cmap='twilight', vmin=-np.pi, vmax=np.pi, shading='nearest')
        fig.colorbar(im2, ax=ax[2], label='Fourier phase (rad)')
        im3 = ax[3].pcolormesh(xE, y, np.abs(C.values), cmap='viridis', shading='nearest')
        fig.colorbar(im3, ax=ax[3], label='|c| (counts)')
        p = '0' if v is None else f'{kk_sums[g].mbar:.0f}'
        if v is not None:
            k = kk[g, 'between']
            E, rows = k['E'], k['rows']
            lo, hi = np.nanpercentile(k['OD'], [1, 99])
            im0 = ax[0].pcolormesh(E, rows, k['OD'], cmap='RdBu', vmin=lo, vmax=hi, shading='nearest')
            fig.colorbar(im0, ax=ax[0], label='OD')
            lim = PHASE_LIM or 1.05 * np.nanmax(np.abs(k['phi']))          # as cell 13
            im1 = ax[1].pcolormesh(E, rows, k['phi'], cmap='twilight_shifted', vmin=-lim, vmax=lim, shading='nearest')
            fig.colorbar(im1, ax=ax[1], label='KK phase (rad)')
        ax[0].set(title=f'{g} ({p} mbar): OD between (raw)', ylabel='marana_dim_1 (px)')
        ax[1].set(title='KK phase per row')
        ax[2].set(title=f'Fourier phase per row (delay ramp {"removed" if d["delay_ramp"] else "kept"}, |c| > {MASK_FRAC:g} max)')
        ax[3].set(title=f'fringe amplitude |c| ({d["n_shots"]} shots)')
        for a in ax:
            a.axvline(line, color='r', ls=':', lw=0.8)
    for a in axs[-1]:
        a.set_xlabel('photon energy (eV)')
        if E_ZOOM: a.set_xlim(*E_ZOOM)
    for a in axs[0]:
        px_top(a)
    fig.suptitle('between, per row: OD and KK phase (raw OD, 0 mbar 58405) | Fourier phase and amplitude of the fringes; '
                 'all shots, saturated kept', fontsize=12)
    plt.show()
'''
run(CMP, 'kk_vs_fourier_maps_between')
print(f'done, figures in {out}', flush=True)
