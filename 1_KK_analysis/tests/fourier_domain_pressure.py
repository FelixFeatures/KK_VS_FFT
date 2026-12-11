"""Fourier domain of 'between' per run (pressure), to choose the sideband filter (10.12.2026).

Runs AFTER the 02 cells c01, c98e5cde, 2464ab70, fft2fn, fft2show, fft2use in the same kernel (via
tests/queue_cell_check.py). Incoherent mean |FFT2(shot x Hann)| per run (cached in db/fft_abs/), same crop as 02
(FFT_E_RANGE). One overview per average (incoherent, coherent): maps per run; along t summed over the sideband band in f1;
along f1 the whole chip summed over all t; each / its DC row (f1 = 0, summed over t); ratios gas / 0 mbar. -> db/plots/fourier_domain/<time>/.
"""
import os
import time
import numpy as np
import matplotlib.pyplot as plt

FD_OUT = f'/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation/db/plots/fourier_domain/{time.strftime("%Y-%m-%d_%H%M%S")}'
os.makedirs(FD_OUT, exist_ok=True)
VAC = 58405
F1_BAND = (0.15, 0.21)       # W+1 along f1 as used in tests/visibility_pressure.py (F1 0.18, width 0.06)
F0_BAND = (-0.03, 0.03)      # W0
FD = {}
for avg in ('incoherent', 'coherent'):
    for r in FFT_RUNS:
        da_ = fft_crop(region_da(ds_runs[r], FFT_REGION))
        res_ = an.hann_fft2(da_, [None], SUBTRACT_MEAN=FFT_SUBTRACT_MEAN, PAD_POW2=False, AVERAGE=avg, run=r,
                            setup=SETUP_RUNS, uniform_e=FFT_UNIFORM_E)
        A_ = np.sqrt(res_['power'].isel(frame=0))                     # incoherent: mean|FFT|; coherent: |FFT(mean frame)|
        epp_ = res_['power'].attrs.get('eV_per_px')
        FD[avg, r] = dict(A=np.asarray(A_.values), f1=A_['freq_1'].values, t=A_['freq_2'].values * H_EVFS / epp_,
                          mbar=float(np.nanmedian(ds_runs[r].mbar)))
runs = sorted(FFT_RUNS, key=lambda r: FD['incoherent', r]['mbar'])
f1, t = FD['incoherent', runs[0]]['f1'], FD['incoherent', runs[0]]['t']
i0 = int(np.argmin(np.abs(f1)))
band = (f1 >= F1_BAND[0]) & (f1 <= F1_BAND[1])
cm = plt.get_cmap('viridis')
col = {r: ('k' if r == VAC else cm(i / max(1, len(runs) - 1))) for i, r in enumerate(runs)}
VAC_ = VAC
C_SB, C_DC, C_ALL = '#E07B24', '#17A2B8', '#7B3FA0'   # orange: W+1 strip, cyan: W0, purple: whole map
for avg in ('incoherent', 'coherent'):
    fig = plt.figure(figsize=(22, 13), layout='constrained')
    gs = fig.add_gridspec(3, len(runs))
    norm = {}
    for i, r in enumerate(runs):
        A = FD[avg, r]['A']
        norm[r] = A[i0].sum()                                         # DC row (f1 = 0) summed over all t
        a = fig.add_subplot(gs[0, i])
        a.pcolormesh(t, f1, np.log10(A / A[i0].max()), cmap='viridis', vmin=-3.5, vmax=-0.5, shading='nearest')
        a.set(xlim=(t.min(), t.max()), ylim=(f1.min(), f1.max()), title=f"{r} ({FD[avg, r]['mbar']:.0f} mbar)",
              xlabel='t (fs)')
        a.add_patch(plt.Rectangle((t.min(), F1_BAND[0]), t.max() - t.min(), F1_BAND[1] - F1_BAND[0], fill=False,
                                  ec=C_SB, lw=1.8))                    # the sideband strip (left column)
        if i == 0:
            a.set_ylabel('f1 (cycles/px)\nlog10 |FFT| / max of the DC row\n'
                         'lines: the sideband strip (left column)')
    a1 = fig.add_subplot(gs[1, :len(runs) // 2]); a2 = fig.add_subplot(gs[1, len(runs) // 2:])
    a3 = fig.add_subplot(gs[2, :len(runs) // 2]); a4 = fig.add_subplot(gs[2, len(runs) // 2:])
    lt = {r: FD[avg, r]['A'][band].sum(0) / norm[r] for r in runs}    # sideband strip, along t
    wt = {r: FD[avg, r]['A'].sum(0) / norm[r] for r in runs}          # whole map, all f1 summed, along t
    lf = {r: FD[avg, r]['A'].sum(1) / norm[r] for r in runs}          # whole map, all t summed, along f1
    for r in runs:
        lab = f"{r} ({FD[avg, r]['mbar']:.0f} mbar)"
        kw = dict(color=col[r], lw=2 if r == VAC_ else 1.1, label=lab)
        a1.semilogy(t, lt[r], **kw); a2.semilogy(t, wt[r], **kw); a4.semilogy(f1, lf[r], **kw)
        if r != VAC_:
            a3.plot(t, lt[r] / lt[VAC_], color=col[r], label=lab)
    a4.set_xlim(-0.05, 0.5)
    for a in (a1, a2, a3):
        a.set_xlim(-500, 500)
    a1.set(title=f'sideband strip of the maps (f1 = {F1_BAND}): its rows summed -> along t, / DC',
           ylabel='|FFT| / DC')
    a2.set(title='whole map: all f1 summed -> along t, / DC', ylabel='|FFT| / DC',
           xlabel='t (fs), Fourier partner of photon energy')
    for a in (a1, a3):
        for sp in a.spines.values():
            sp.set_edgecolor(C_SB); sp.set_linewidth(3)
    a3.set(title='sideband strip along t: gas / 0 mbar', xlabel='t (fs), Fourier partner of photon energy', ylabel='ratio', ylim=(0, 4))
    a4.set(title='whole map: all t summed -> along f1, / DC', xlabel='f1 (cycles/px), across the fringes', ylabel='|FFT| / DC')
    for a in (a1, a2, a3, a4):
        a.grid(alpha=0.3)
    a1.legend(fontsize=7)
    what = 'mean over shots of |FFT(shot)|' if avg == 'incoherent' else '|FFT(mean frame)| = |mean over shots of FFT|'
    fig.suptitle(f"Fourier domain of '{FFT_REGION}' per run, {avg}: {what}, {FFT_E_RANGE} eV; DC = the f1 = 0 row "
                 f"summed over all t; noise floor kept", fontsize=12)
    fig.savefig(f'{FD_OUT}/fourier_overview_{avg}.png', dpi=90, bbox_inches='tight')
    plt.close(fig)
print('figures in', FD_OUT, flush=True)
