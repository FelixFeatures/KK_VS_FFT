# QUEUE #3 -> 02_analysis.ipynb, new markdown + code cell directly AFTER cell id 'fft2use' (after #2 if that goes in).
# Needs FFT_RUNS, FFT_REGION, FFT_E_RANGE, FFT_SUBTRACT_MEAN, FFT_UNIFORM_E, fft_crop, region_da, ds_runs, PAIRS,
# SETUP_RUNS, H_EVFS from the cells above. Requested 10.12.2026 ("where we select the side peak").
# --- markdown cell ---
# ### Side peak: selection and Fourier overview
# `VIS_F1`, `VIS_WIDTH`: the side peak used for the fringe visibility (window W+1 = VIS_F1 +- VIS_WIDTH/2 along f1,
# all t; W0 the same around 0; definition on slide 13 of Results/KKR_V0.pptx). The overview shows, per run, the
# 2D |FFT| of `FFT_REGION` (log, / max of the DC row) with the side-peak strip, then: the strip summed along t,
# gas / 0 mbar, and the whole map summed along t and along f1. All divided by DC = the f1 = 0 row summed over all t.
# Two figures: coherent (|FFT of the mean frame|) and incoherent (mean over shots of |FFT|); noise floor kept.
# --- code cell ---
importlib.reload(an)
VIS_F1 = 0.18                # side peak along f1 (cycles/px), the same for all runs (mean of the sideband fits)
VIS_WIDTH = 0.06             # width of W+1 and W0 along f1 (cycles/px); along t nothing is cut
FOV_VAC = PAIRS[0][1]        # 0 mbar run for the ratio
FOV_COLOR = '#E07B24'        # colour of the side-peak strip (maps) and of the panels that use it

fov = {}
for avg in ('incoherent', 'coherent'):
    for r in FFT_RUNS:
        da_ = fft_crop(region_da(ds_runs[r], FFT_REGION))
        res_ = an.hann_fft2(da_, [None], SUBTRACT_MEAN=FFT_SUBTRACT_MEAN, PAD_POW2=False, AVERAGE=avg, run=r,
                            setup=SETUP_RUNS, uniform_e=FFT_UNIFORM_E)
        A_ = np.sqrt(res_['power'].isel(frame=0))                     # incoherent: mean|FFT|; coherent: |FFT(mean)|
        fov[avg, r] = dict(A=np.asarray(A_.values), f1=A_['freq_1'].values,
                           t=A_['freq_2'].values * H_EVFS / res_['power'].attrs.get('eV_per_px'),
                           mbar=float(np.nanmedian(ds_runs[r].mbar)))
fov_runs = sorted(FFT_RUNS, key=lambda r: fov['incoherent', r]['mbar'])
F1_, T_ = fov['incoherent', fov_runs[0]]['f1'], fov['incoherent', fov_runs[0]]['t']
i0_ = int(np.argmin(np.abs(F1_)))
strip_ = (F1_ >= VIS_F1 - VIS_WIDTH / 2) & (F1_ <= VIS_F1 + VIS_WIDTH / 2)
cm_ = plt.get_cmap('viridis')
col_ = {r: ('k' if r == FOV_VAC else cm_(i / max(1, len(fov_runs) - 1))) for i, r in enumerate(fov_runs)}
for avg in ('coherent', 'incoherent'):
    fig = plt.figure(figsize=(22, 13), layout='constrained')
    gs = fig.add_gridspec(3, len(fov_runs))
    for i, r in enumerate(fov_runs):
        A = fov[avg, r]['A']
        a = fig.add_subplot(gs[0, i])
        a.pcolormesh(T_, F1_, np.log10(A / A[i0_].max()), cmap='viridis', vmin=-3.5, vmax=-0.5, shading='nearest')
        a.add_patch(plt.Rectangle((T_.min(), VIS_F1 - VIS_WIDTH / 2), T_.max() - T_.min(), VIS_WIDTH, fill=False,
                                  ec=FOV_COLOR, lw=1.8))
        a.set(xlim=(T_.min(), T_.max()), ylim=(F1_.min(), F1_.max()), xlabel='t (fs)',
              title=f"{r} ({fov[avg, r]['mbar']:.0f} mbar)")
        if i == 0:
            a.set_ylabel('f1 (cycles/px)\nlog10 |FFT| / max of the DC row\nbox: side-peak strip')
    a1 = fig.add_subplot(gs[1, :len(fov_runs) // 2]); a2 = fig.add_subplot(gs[1, len(fov_runs) // 2:])
    a3 = fig.add_subplot(gs[2, :len(fov_runs) // 2]); a4 = fig.add_subplot(gs[2, len(fov_runs) // 2:])
    dc = {r: fov[avg, r]['A'][i0_].sum() for r in fov_runs}          # DC row summed over all t
    lt = {r: fov[avg, r]['A'][strip_].sum(0) / dc[r] for r in fov_runs}
    for r in fov_runs:
        A = fov[avg, r]['A']
        kw = dict(color=col_[r], lw=2 if r == FOV_VAC else 1.1, label=f"{r} ({fov[avg, r]['mbar']:.0f} mbar)")
        a1.semilogy(T_, lt[r], **kw)
        a2.semilogy(T_, A.sum(0) / dc[r], **kw)
        a4.semilogy(F1_, A.sum(1) / dc[r], **kw)
        if r != FOV_VAC:
            a3.plot(T_, lt[r] / lt[FOV_VAC], color=col_[r])
    a1.set(title=f'side-peak strip (f1 = {VIS_F1} +- {VIS_WIDTH / 2:g}): its rows summed -> along t, / DC',
           ylabel='|FFT| / DC', xlim=(-500, 500))
    a3.set(title=f'side-peak strip along t: gas / 0 mbar ({FOV_VAC})', xlabel='t (fs), Fourier partner of photon energy',
           ylabel='ratio', ylim=(0, 4), xlim=(-500, 500))
    a2.set(title='whole map: all f1 summed -> along t, / DC', ylabel='|FFT| / DC', xlim=(-500, 500),
           xlabel='t (fs), Fourier partner of photon energy')
    a4.set(title='whole map: all t summed -> along f1, / DC', ylabel='|FFT| / DC', xlim=(-0.05, 0.5),
           xlabel='f1 (cycles/px), across the fringes')
    for a in (a1, a2, a3, a4):
        a.grid(alpha=0.3)
    for a in (a1, a3):
        for sp in a.spines.values():
            sp.set_edgecolor(FOV_COLOR); sp.set_linewidth(3)
    a1.legend(fontsize=7)
    what = 'mean over shots of |FFT(shot)|' if avg == 'incoherent' else '|FFT(mean frame)| = |mean over shots of FFT|'
    fig.suptitle(f"Fourier domain of '{FFT_REGION}' per run, {avg}: {what}, {FFT_E_RANGE} eV; DC = the f1 = 0 row "
                 f"summed over all t; noise floor kept", fontsize=12)
    plt.show()
