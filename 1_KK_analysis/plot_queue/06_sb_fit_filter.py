# REPLACES cell sb_fit of 02_analysis.ipynb (filter figure: dashed contour of the flat part added)
importlib.reload(an)
from scipy.optimize import curve_fit
an.publish('sb_fit')              # this cell's code -> the full-data job
# Sideband position per run: 2D Gaussian fitted to |FFT| (fft_res of the cell above, frame SB_FRAME) inside SB_BOX.
# Axes: f1 = fringe frequency along marana_dim_1 (cycles/px); f2 along the energy axis (cycles/px, or cycles/eV on a
# uniform grid), shown as time t = f2 / (eV per px) x h (fs). Then the mean over all runs = SB_SHIFT (shift
# statistics): plain mean, spread (std), error of the mean, weighted mean (1/sigma^2 of the fits).


def gauss2d(X, A, c1, c2, s1, s2, B):
    """2D Gaussian (axes aligned) + constant offset; X = (f1, f2) flattened."""
    x1, x2 = X
    return A * np.exp(-0.5 * ((x1 - c1) / s1) ** 2 - 0.5 * ((x2 - c2) / s2) ** 2) + B


def t_per_f2(res):
    """fs per unit of f2: h / (eV per px) on the pixel axis, h on a uniform energy grid (f2 in cycles/eV)."""
    epp = res['power'].attrs.get('eV_per_px')
    return H_EVFS / epp if epp else H_EVFS


sb_fit = {}
for r in FFT_RUNS:
    res = fft_res[r]
    P = res['power'].isel(frame=SB_FRAME)
    k = t_per_f2(res)
    F1, F2 = P['freq_1'].values, P['freq_2'].values
    m1 = (F1 >= SB_BOX['f1'][0]) & (F1 <= SB_BOX['f1'][1])
    m2 = (F2 * k >= min(SB_BOX['t'])) & (F2 * k <= max(SB_BOX['t']))
    Z = np.sqrt(np.asarray(P.values)[np.ix_(m1, m2)])                # |FFT| inside the box
    x1, x2 = np.meshgrid(F1[m1], F2[m2], indexing='ij')
    p0 = [Z.max() - np.median(Z), SB_GUESS['f1'], SB_GUESS['t'] / k, SB_GUESS['s1'], abs(SB_GUESS['st'] / k),
          np.median(Z)]
    lo = [0, F1[m1].min(), F2[m2].min(), 1e-4, 1e-4, -np.inf]
    hi = [np.inf, F1[m1].max(), F2[m2].max(), np.ptp(F1[m1]), np.ptp(F2[m2]), np.inf]
    try:
        popt, pcov = curve_fit(gauss2d, (x1.ravel(), x2.ravel()), Z.ravel(), p0=p0, bounds=(lo, hi), maxfev=20000)
        perr = np.sqrt(np.diag(pcov))
    except Exception as e:                                             # noqa
        print(f'run {r}: fit failed ({e})'); continue
    sb_fit[r] = dict(mbar=float(np.nanmedian(ds_runs[r].mbar)), f1=popt[1], f2=popt[2], f1_err=perr[1], f2_err=perr[2],
                     s1=popt[3], s2=popt[4], A=popt[0], B=popt[5], t=popt[2] * k, t_err=perr[2] * k, k=k,
                     box=Z / Z.max(), F1=F1[m1], F2=F2[m2])

runs_fit = sorted(sb_fit, key=lambda r: sb_fit[r]['mbar'])
f1s = np.array([sb_fit[r]['f1'] for r in runs_fit]); f2s = np.array([sb_fit[r]['f2'] for r in runs_fit])
e1 = np.array([sb_fit[r]['f1_err'] for r in runs_fit]); e2 = np.array([sb_fit[r]['f2_err'] for r in runs_fit])
k = sb_fit[runs_fit[0]]['k']
w1, w2 = 1 / np.maximum(e1, 1e-12) ** 2, 1 / np.maximum(e2, 1e-12) ** 2
SB_SHIFT = dict(f1=f1s.mean(), f2=f2s.mean(), f1_std=f1s.std(ddof=1), f2_std=f2s.std(ddof=1),
                f1_sem=f1s.std(ddof=1) / np.sqrt(len(f1s)), f2_sem=f2s.std(ddof=1) / np.sqrt(len(f2s)),
                f1_w=(w1 * f1s).sum() / w1.sum(), f2_w=(w2 * f2s).sum() / w2.sum(), runs=runs_fit)
SB_SHIFT.update(t=SB_SHIFT['f2'] * k, t_std=SB_SHIFT['f2_std'] * k, t_sem=SB_SHIFT['f2_sem'] * k)
print(f'{"run":>6} {"mbar":>7} {"f1 (c/px)":>18} {"f2 (c/px)":>20} {"t (fs)":>14} {"sigma1":>8} {"sigma_t (fs)":>12}')
for r in runs_fit:
    q = sb_fit[r]
    print(f'{r:>6} {q["mbar"]:7.1f} {q["f1"]:9.5f} +- {q["f1_err"]:.5f} {q["f2"]:+10.5f} +- {q["f2_err"]:.5f} '
          f'{q["t"]:7.1f} +- {q["t_err"]:4.1f} {q["s1"]:8.4f} {abs(q["s2"] * q["k"]):12.1f}')
print(f'SB_SHIFT (mean of {len(runs_fit)} runs): f1 = {SB_SHIFT["f1"]:.5f} +- {SB_SHIFT["f1_std"]:.5f} (std) '
      f'+- {SB_SHIFT["f1_sem"]:.5f} (sem), f2 = {SB_SHIFT["f2"]:+.5f} +- {SB_SHIFT["f2_std"]:.5f} (std), '
      f't = {SB_SHIFT["t"]:.1f} +- {SB_SHIFT["t_std"]:.1f} fs (std); weighted: f1 {SB_SHIFT["f1_w"]:.5f}, '
      f'f2 {SB_SHIFT["f2_w"]:+.5f}')

# one overall plot: box (mean of the normalised |FFT| of all runs) with every centre | f1 vs pressure | t vs pressure
cm = plt.get_cmap('viridis')
pr_ = np.array([sb_fit[r]['mbar'] for r in runs_fit])
col = {r: cm(i / max(len(runs_fit) - 1, 1)) for i, r in enumerate(runs_fit)}
fig, ax = plt.subplots(1, 3, figsize=(19, 4.8), layout='constrained', gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
q0 = sb_fit[runs_fit[0]]
same = all(sb_fit[r]['box'].shape == q0['box'].shape for r in runs_fit)
if same:
    M = np.mean([sb_fit[r]['box'] for r in runs_fit], axis=0)
    im = ax[0].imshow(M, origin='lower', aspect='auto', cmap='viridis',
                      extent=[q0['F2'][0] * k, q0['F2'][-1] * k, q0['F1'][0], q0['F1'][-1]])
    fig.colorbar(im, ax=ax[0], label='|FFT| / max, mean of the runs')
for r in runs_fit:
    q = sb_fit[r]
    ax[0].errorbar(q['t'], q['f1'], xerr=q['t_err'], yerr=q['f1_err'], fmt='x', ms=10, mew=2, color=col[r],
                   label=f'{r} ({q["mbar"]:.0f} mbar)')
ax[0].errorbar(SB_SHIFT['t'], SB_SHIFT['f1'], xerr=SB_SHIFT['t_std'], yerr=SB_SHIFT['f1_std'], fmt='+', ms=14,
               color='r', mew=2, label='SB_SHIFT (mean +- std)')
ax[0].plot(SB_GUESS['t'], SB_GUESS['f1'], 'wx', ms=8, label='guess')
ax[0].set(xlabel='time along the energy axis (fs)', ylabel='f1 (cycles/px)', title='sideband box (SB_BOX) and fitted centres')
ax[0].legend(fontsize=7, loc='upper left')
for a, key, err, mean, std, lab in ((ax[1], 'f1', 'f1_err', SB_SHIFT['f1'], SB_SHIFT['f1_std'], 'f1 (cycles/px)'),
                                    (ax[2], 't', 't_err', SB_SHIFT['t'], SB_SHIFT['t_std'], 'delay t (fs)')):
    a.axhspan(mean - std, mean + std, color='r', alpha=0.12, lw=0)
    a.axhline(mean, color='r', lw=1, label=f'mean {mean:.4g} +- {std:.2g} (std)')
    for r in runs_fit:
        q = sb_fit[r]
        a.errorbar(q['mbar'], q[key], yerr=q[err], fmt='x', ms=9, mew=2, color=col[r])
    a.set(xlabel='pressure (mbar)', ylabel=lab, xscale='symlog', title=f'{lab.split(" (")[0]} per run')
    a.legend(fontsize=8)
sec = ax[2].secondary_yaxis('right', functions=(lambda t: t / k, lambda f: f * k))
sec.set_ylabel('f2 (cycles/px)' if q0['k'] != H_EVFS else 'f2 (cycles/eV)')
fig.suptitle(f'sideband of the fringes, region {FFT_REGION}, energy window {FFT_E_RANGE} eV, '
             f'{FFT_AVERAGE} |FFT|; 2D Gaussian per run', fontsize=12)
plt.show()

# --- the Fourier filter of the phase retrieval (SB_FILTER of the FFT cell): what is kept of the FFT plane ---------
SB_BAND = FY_BAND                                                     # f1 range of the filter (cycles/px)
SB_TRANGE = SB_FILTER_T if SB_FILTER == 'box' else None               # delays kept (fs); None: the whole row
ncol = 4
nrow = int(np.ceil(len(runs_fit) / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.9 * nrow), squeeze=False, layout='constrained')
for a, r in zip(axs.ravel(), runs_fit):
    res = fft_res[r]
    P = res['power'].isel(frame=SB_FRAME)
    kr = t_per_f2(res)
    F1, F2 = P['freq_1'].values, P['freq_2'].values
    w1 = an._taper(F1, SB_BAND[0], SB_BAND[1], SB_FILTER_TAPER)
    w2 = np.ones(len(F2)) if SB_TRANGE is None else an._taper(F2 * kr, min(SB_TRANGE), max(SB_TRANGE), SB_FILTER_TAPER)
    H = np.outer(w1, w2)
    Af = np.sqrt(np.asarray(P.values)) * H                            # |FFT| x filter: 0 outside
    lg = np.log10(np.where(Af > 0, Af, np.nan))
    ext = [F2[0] * kr, F2[-1] * kr, F1[0], F1[-1]]
    im = a.imshow(lg, origin='lower', aspect='auto', cmap='viridis', extent=ext,
                  vmin=np.nanpercentile(lg, 5), vmax=np.nanmax(lg))
    a.set_facecolor('k')                                               # filtered out (0) = black
    a.contour(F2 * kr, F1, H, levels=[1e-6], colors='w', linewidths=0.8)            # filter edge (0 outside)
    a.contour(F2 * kr, F1, H, levels=[0.999], colors='w', linewidths=0.8, linestyles='--')   # flat part (1 inside)
    q = sb_fit[r]
    a.plot(q['t'], q['f1'], 'x', color='r', ms=10, mew=2, label='fit of this run')
    a.plot(SB_SHIFT['t'], SB_SHIFT['f1'], '+', color='w', ms=12, mew=2, label='SB_SHIFT')
    a.set(title=f'{r} ({q["mbar"]:.0f} mbar)', xlabel='time along the energy axis (fs)', ylabel='f1 (cycles/px)')
    fig.colorbar(im, ax=a, label='log10 |FFT x filter|')
axs.ravel()[0].legend(fontsize=7, loc='lower left')
for a in axs.ravel()[len(runs_fit):]:
    a.set_visible(False)
fig.suptitle(f'Fourier filter SB_FILTER = {SB_FILTER!r} ({SB_FILTER_TAPER}): f1 {SB_BAND[0]:.3f}..{SB_BAND[1]:.3f} cycles/px, '
             f'{"all delays" if SB_TRANGE is None else f"t {SB_TRANGE[0]:.0f}..{SB_TRANGE[1]:.0f} fs"}; everything else set to 0; solid = edge, dashed = flat part',
             fontsize=12)
plt.show()

