"""Local plots from db/plots/pressure_kk/bins_sunday.npz (made by tests/pressure_bins_export.py on jhub), 10.12.2026.

1) Redirection: where the light goes with gas (share of each 10-row band in its energy column, gas run - 0 mbar),
   the share of 'between', the row centroid shift, and the positions of the two 'between' lobes vs pressure.
2) KK binned by the measured pressure, per run, for the regions 'between', 'signal' and 'signal+between' (rows of
   both summed as one region). Every fine bin (0.1 mbar, gauge reading as measured) is one row; NO cut on shots per
   bin. OD = -ln[(S_bin / n_bin) / (S_0mbar / N_0mbar)], 0 mbar = all shots of 58405, KK as cell kk_od of 02
   (phi = -1/2 H[OD], zero padded x8, no baseline). Same data rules as 02 (all shots after SKIP, saturated kept).
Run (Mac):  .venv/bin/python 1_KK_analysis/tests/pressure_kk_plots.py
"""
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, 'db/plots/pressure_kk/bins_sunday.npz')
OUT = os.path.join(ROOT, 'db/plots/pressure_kk', time.strftime('%Y-%m-%d_%H%M%S'))
os.makedirs(OUT, exist_ok=True)

E_LINE = 23.08702                     # He 1s3p
ZOOM = (22.85, 23.40)
VAC = 58405
z = np.load(SRC)
RUNS = [int(r) for r in z['runs'] if r != VAC]
B0 = z['d1_band0']                    # first row of each 10-row band
E_px = z['E']
o = np.argsort(E_px)
GRID = np.arange(E_px.min(), E_px.max(), np.abs(np.diff(E_px)).min())
GE = np.r_[GRID - 0.5 * (GRID[1] - GRID[0]), GRID[-1] + 0.5 * (GRID[1] - GRID[0])]   # bin edges for pcolormesh


def rows(lo, hi):
    return (B0 >= lo) & (B0 < hi)


REG = {'signal': rows(1100, 1360), 'between': rows(1360, 1460), 'signal+between': rows(1100, 1460),
       'gap': rows(1460, 1500), 'reference': rows(1500, 1550), 'all': rows(1100, 1550)}

bands = {r: z[f'{r}_bands'].astype('float64') for r in z['runs']}
pbin = {r: z[f'{r}_p'] for r in z['runs']}
nbin = {r: z[f'{r}_n'] for r in z['runs']}
pshot = {r: z[f'{r}_pshot'] for r in z['runs']}
V = bands[VAC].sum(0) / nbin[VAC].sum()                               # 0 mbar: mean per shot (band, px)
pmean = {r: float(np.sum(pbin[r] * nbin[r]) / nbin[r].sum()) for r in RUNS}
RUNS = sorted(RUNS, key=pmean.get)
cmap = plt.get_cmap('viridis')
yc = B0 + 4.5
col = {r: cmap(i / max(1, len(RUNS) - 1)) for i, r in enumerate(RUNS)}


def to_grid(v):
    v = np.atleast_2d(v)
    out = np.full((v.shape[0], len(GRID)), np.nan)
    for i in range(v.shape[0]):
        ok = np.isfinite(v[i][o])
        if ok.sum() > 2:
            out[i] = np.interp(GRID, E_px[o][ok], v[i][o][ok])
    return out


def kk_phase(od, pad=8):
    """As cell kk_od of 02: phi = -1/2 H[OD] along energy, zero padded, no baseline."""
    n = od.shape[-1]; m = pad * n; s0 = (m - n) // 2
    zz = np.zeros(od.shape[:-1] + (m,)); zz[..., s0:s0 + n] = od
    return -0.5 * np.imag(hilbert(zz, axis=-1))[..., s0:s0 + n]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=90, bbox_inches='tight'); plt.close(fig)
    print('->', os.path.join(OUT, name))


zm = (GRID >= ZOOM[0]) & (GRID <= ZOOM[1])

# ===================================================================== 1) redirection
share = lambda M: M / M[REG['all']].sum(0, keepdims=True)            # share of each band in its energy column
with np.errstate(divide='ignore', invalid='ignore'):
    shV = share(V)
    run_mean = {r: bands[r].sum(0) / nbin[r].sum() for r in RUNS}
    dsh = {r: share(run_mean[r]) - shV for r in RUNS}                    # (band, px)

fig = plt.figure(figsize=(22, 13), layout='constrained')
gs = fig.add_gridspec(3, len(RUNS))
WIN = (('below line 23.02-23.06 eV', 23.02, 23.06, 'C0'), ('above line 23.11-23.17 eV', 23.11, 23.17, 'C3'),
       ('off line 22.40-22.60 eV', 22.40, 22.60, 'grey'))
for i, r in enumerate(RUNS):
    a = fig.add_subplot(gs[0, i])
    for lab, e0, e1, c in WIN:
        w = (E_px > e0) & (E_px < e1)
        a.plot(yc, run_mean[r][:, w].sum(1) / w.sum(), color=c, lw=1.4, label=lab)
        a.plot(yc, V[:, w].sum(1) / w.sum(), color=c, lw=0.9, ls='--')
    for y in (1360, 1460, 1500):
        a.axvline(y, color='k', lw=0.6)
    a.set(yscale='log', title=f'{r} ({pmean[r]:.0f} mbar)', xlabel='marana_dim_1 (px)')
    a.tick_params(labelsize=7)
    if i == 0:
        a.set_ylabel('counts / shot / px column\n(solid gas, dashed 0 mbar)')
        a.legend(fontsize=6)
    a.text(1410, a.get_ylim()[0] * 1.5, 'between', ha='center', fontsize=7)
a1 = fig.add_subplot(gs[1, :len(RUNS) // 2])
a2 = fig.add_subplot(gs[1, len(RUNS) // 2:])
a3 = fig.add_subplot(gs[2, :len(RUNS) // 2])
a4 = fig.add_subplot(gs[2, len(RUNS) // 2:])
sb = REG['signal+between']
cen = lambda M: (M[sb] * yc[sb, None]).sum(0) / M[sb].sum(0)
a1.plot(GRID, to_grid(shV[REG['between']].sum(0))[0], 'k', lw=2, label=f'{VAC} (0 mbar)')
lobes = {}
for r in RUNS:
    fb = to_grid(share(run_mean[r])[REG['between']].sum(0))[0]
    a1.plot(GRID, fb, color=col[r], label=f'{r} ({pmean[r]:.0f} mbar)')
    a2.plot(GRID, to_grid(cen(run_mean[r]) - cen(V))[0], color=col[r], label=f'{r}')
for a, t, yl in ((a1, "share of the column light in 'between' (rows 1360-1460)", 'share'),
                 (a2, "row centroid of the light in signal+between (1100-1460): gas - 0 mbar", 'shift (px), + = up')):
    a.axvline(E_LINE, color='r', ls=':', lw=0.8); a.axhline(0, color='grey', lw=0.5)
    a.set(xlim=ZOOM, title=t, ylabel=yl, xlabel='photon energy (eV)'); a.legend(fontsize=7)


# lobe positions per fine bin and per run: maxima of the 'between' share gain on each side of the line
dfb = lambda M: to_grid(share(M)[REG['between']].sum(0) - shV[REG['between']].sum(0))[0]
lo_w = (GRID > E_LINE - 0.15) & (GRID < E_LINE - 0.004)
hi_w = (GRID > E_LINE + 0.004) & (GRID < E_LINE + 0.15)
for r in RUNS:
    with np.errstate(divide='ignore', invalid='ignore'):
        pts = []
        for k in range(len(pbin[r])):
            d = dfb(bands[r][k] / nbin[r][k])
            if np.isfinite(d[lo_w]).any() and np.isfinite(d[hi_w]).any():
                pts.append((pbin[r][k], nbin[r][k], GRID[lo_w][np.nanargmax(d[lo_w])], GRID[hi_w][np.nanargmax(d[hi_w])]))
        pts = np.array(pts)
        d = dfb(run_mean[r])
    lobes[r] = (GRID[lo_w][np.nanargmax(d[lo_w])], GRID[hi_w][np.nanargmax(d[hi_w])])
    s = 4 + 30 * pts[:, 1] / pts[:, 1].max()
    a3.scatter(pts[:, 0], 1e3 * (E_LINE - pts[:, 2]), s=s, color=col[r], alpha=0.25, marker='v', lw=0)
    a3.scatter(pts[:, 0], 1e3 * (pts[:, 3] - E_LINE), s=s, color=col[r], alpha=0.25, marker='^', lw=0)
    a3.plot(pmean[r], 1e3 * (E_LINE - lobes[r][0]), 'v', color=col[r], mec='k', ms=9)
    a3.plot(pmean[r], 1e3 * (lobes[r][1] - E_LINE), '^', color=col[r], mec='k', ms=9)
pp = np.array([1, 500])
ref_r = RUNS[len(RUNS) // 2]
y0 = 1e3 * (lobes[ref_r][1] - E_LINE)
a3.plot(pp, y0 * pp / pmean[ref_r], 'k--', lw=0.7, label='guide: ~ p')
a3.plot(pp, y0 * np.sqrt(pp / pmean[ref_r]), 'k:', lw=0.7, label='guide: ~ sqrt(p)')
a3.set(xscale='log', yscale='log', xlim=(0.5, 600), ylim=(2, 200), xlabel='measured pressure (mbar)',
       ylabel='|E_lobe - E_1s3p| (meV)',
       title="'between' lobes: v below / ^ above the line; big = whole run, small = 0.1 mbar bins (size ~ shots)")
a3.legend(fontsize=7)

# light balance in the line window, mean per shot (no normalisation): gas / 0 mbar per region
lw = (E_px > 22.95) & (E_px < 23.25)
ow = (E_px > 22.30) & (E_px < 22.70)
for reg, ls in (('signal', '-'), ('between', '-'), ('gap', '-'), ('reference', '-'), ('all', '--')):
    y = [run_mean[r][REG[reg]][:, lw].sum() / V[REG[reg]][:, lw].sum() for r in RUNS]
    a4.plot([pmean[r] for r in RUNS], y, ls, marker='o', label=f'{reg}, 22.95-23.25 eV')
y = [run_mean[r][REG['all']][:, ow].sum() / V[REG['all']][:, ow].sum() for r in RUNS]
a4.plot([pmean[r] for r in RUNS], y, 'k:', marker='s', label='all rows, 22.30-22.70 eV (off line)')
a4.axhline(1, color='grey', lw=0.5)
a4.set(xscale='log', yscale='log', xlabel='measured pressure (mbar)', ylabel='mean per shot: gas / 0 mbar',
       title='light per region in the line window, gas run / 0 mbar run (raw, no normalisation)')
a4.legend(fontsize=7)
fig.suptitle('Redirection: Sunday 24.4 eV series, 0 mbar 58405, all shots (SKIP 5, saturated kept), settings plan1',
             fontsize=12)
save(fig, 'redirection.png')

# ===================================================================== 2) KK binned by pressure
summary = {}
for name in ('between', 'signal', 'signal+between'):
    m = REG[name]
    fig, axs = plt.subplots(len(RUNS), 5, figsize=(24, 3.3 * len(RUNS)), layout='constrained',
                            gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 0.35]))
    for ax, r in zip(axs, RUNS):
        S = bands[r][:, m].sum(1)                                     # (bin, px)
        with np.errstate(divide='ignore', invalid='ignore'):
            od = -np.log((S / nbin[r][:, None]) / V[m].sum(0))
            od[~np.isfinite(od)] = np.nan
        OD = to_grid(od)
        okr = np.isfinite(OD).all(1)
        PH = np.full_like(OD, np.nan); PH[okr] = kk_phase(OD[okr])
        summary[name, r] = (pbin[r], nbin[r], OD, PH)
        k = np.argsort(pbin[r]); p = pbin[r][k]
        pe = np.r_[p[0] - 0.05, 0.5 * (p[1:] + p[:-1]), p[-1] + 0.05]
        lo, hi = np.nanpercentile(OD[:, zm], [1, 99])
        fig.colorbar(ax[0].pcolormesh(GE, pe, OD[k], cmap='RdBu', vmin=lo, vmax=hi, shading='flat'),
                     ax=ax[0], label='OD')
        pl = np.nanpercentile(np.abs(PH[:, zm]), 99)
        fig.colorbar(ax[1].pcolormesh(GE, pe, PH[k], cmap='twilight_shifted', vmin=-pl, vmax=pl, shading='flat'),
                     ax=ax[1], label='phase KK (rad)')
        nc = plt.get_cmap('plasma')
        for j, kk_ in enumerate(k):
            c = nc(j / max(1, len(k) - 1))
            ax[2].plot(GRID, OD[kk_], color=c, lw=0.6, alpha=0.6)
            ax[3].plot(GRID, PH[kk_], color=c, lw=0.6, alpha=0.6)
        w = nbin[r] / nbin[r].sum()
        ax[2].plot(GRID, np.nansum(OD * w[:, None], 0), 'k', lw=1.2, label='shot-weighted mean of the bins')
        ax[3].plot(GRID, np.nansum(PH * w[:, None], 0), 'k', lw=1.2)
        ax[4].barh(p, nbin[r][k], height=0.08, color='grey')
        ax[0].set(ylabel='measured pressure (mbar)', title=f'{r}: OD per 0.1 mbar bin ({len(k)} bins)')
        ax[1].set(title='phase KK per bin')
        ax[2].set(title=f'OD per bin (colour: low -> high p), {name}', ylabel='OD')
        ax[3].set(title='phase KK per bin', ylabel='rad'); ax[3].axhline(0, color='grey', lw=0.5)
        ax[4].set(title='shots per bin', ylim=(pe[0], pe[-1])); ax[4].tick_params(labelsize=7)
        ax[2].legend(fontsize=7, loc='lower left')
        for a in ax[:4]:
            a.set_xlim(ZOOM); a.axvline(E_LINE, color='r', ls=':', lw=0.8)
    for a in axs[-1, :4]:
        a.set_xlabel('photon energy (eV)')
    fig.suptitle(f"KK binned by measured pressure (0.1 mbar fine bins, no shot cut), region '{name}', "
                 f'0 mbar = all {nbin[VAC].sum()} shots of {VAC}', fontsize=12)
    save(fig, f'kk_pbins_{name.replace("+", "_")}.png')

# all bins of all runs on one pressure axis: phase KK and OD / p, three regions side by side
fig, axs = plt.subplots(2, 3, figsize=(21, 12), layout='constrained', sharey=True)
for j, name in enumerate(('between', 'signal', 'signal+between')):
    P_, OD_, PH_, run_of = [], [], [], []
    for r in RUNS:
        p, n, OD, PH = summary[name, r]
        k = np.argsort(p)
        P_ += list(p[k]); OD_ += list(OD[k]); PH_ += list(PH[k]); run_of += [r] * len(k)
    P_, OD_, PH_ = np.array(P_), np.array(OD_), np.array(PH_)
    idx = np.arange(len(P_) + 1) - 0.5
    pl = np.nanpercentile(np.abs(PH_[:, zm]), 99)
    fig.colorbar(axs[0, j].pcolormesh(GE, idx, PH_, cmap='twilight_shifted', vmin=-pl, vmax=pl), ax=axs[0, j],
                 label='phase KK (rad)')
    with np.errstate(divide='ignore', invalid='ignore'):
        ODp = OD_ / np.clip(P_, 0.5, None)[:, None]
    ol = np.nanpercentile(np.abs(ODp[:, zm]), 99)
    fig.colorbar(axs[1, j].pcolormesh(GE, idx, ODp, cmap='RdBu', vmin=-ol, vmax=ol), ax=axs[1, j],
                 label='OD / p (1/mbar)')
    axs[0, j].set_title(f"{name}: phase KK, every 0.1 mbar bin of every run")
    axs[1, j].set_title(f'{name}: OD / measured p (linear absorption = same colour at all p)')
    starts = [i for i in range(len(run_of)) if i == 0 or run_of[i] != run_of[i - 1]]
    for a in axs[:, j]:
        a.set_xlim(ZOOM); a.axvline(E_LINE, color='r', ls=':', lw=0.8)
        for s in starts[1:]:
            a.axhline(s - 0.5, color='w', lw=0.8)
    axs[1, j].set_xlabel('photon energy (eV)')
    if j == 0:
        for a in axs[:, 0]:
            a.set_yticks(starts); a.set_yticklabels([f'{run_of[s]}: {P_[s]:.1f} mbar' for s in starts], fontsize=8)
            a.set_ylabel('bins sorted by pressure (one block per run)')
fig.suptitle('all pressure bins on one axis (bins of a run stacked, low -> high p)', fontsize=12)
save(fig, 'kk_pbins_all.png')

for r in RUNS:
    ps = pshot[r]
    print(f'{r}: {nbin[r].sum()} shots, {len(pbin[r])} bins, p {ps.min():.2f} .. {ps.max():.2f} mbar '
          f'(median {np.median(ps):.2f}), lobes {1e3 * (lobes[r][0] - E_LINE):+.0f} / {1e3 * (lobes[r][1] - E_LINE):+.0f} meV')
