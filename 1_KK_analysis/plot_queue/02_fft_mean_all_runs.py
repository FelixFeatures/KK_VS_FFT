# QUEUE #2 (candidate, decision plot) -> 02_analysis.ipynb, new code cell directly AFTER cell id 'fft2use' (needs
# FFT_RUNS, FFT_REGION, FFT_FRAMES, FFT_UNIFORM_E, FFT_SUBTRACT_MEAN, fft_crop, FY_BAND, SB_BOX, SB_FILTER_T, ds_runs,
# SETUP_RUNS, H_EVFS from the cells above). Requested 10.12.2026: one map of the mean |FFT| over ALL runs, to choose
# the sideband and the fringe-visibility measure (the same setting for every run).
# --- code cell ---
importlib.reload(an)
# Mean |FFT| of the FFT_REGION over all runs of FFT_RUNS, two averages side by side:
#   incoherent: mean over the shots of |FFT2(shot x Hann)| (fringes that move from shot to shot stay visible)
#   coherent:   |FFT2(mean frame x Hann)| (only fringes with a stable phase survive)
# then the plain mean over the runs (no weighting, no normalisation; FFTM_NORM switches one on).
FFTM_NORM = None             # None: plain mean over the runs; 'dc': each run divided by its |FFT| at frequency 0 first
FFTM_FMAX = 0.5              # shown |f1| <= FFTM_FMAX cycles/px (Nyquist 0.5)

fftm = {}
for avg in ('incoherent', 'coherent'):
    acc = []
    for r in FFT_RUNS:
        da_ = region_da(ds_runs[r], FFT_REGION)
        if FFT_UNIFORM_E:
            da_ = an.uniform(da_, CAL)
        da_ = fft_crop(da_)
        res_ = an.hann_fft2(da_, [None], SUBTRACT_MEAN=FFT_SUBTRACT_MEAN, PAD_POW2=False, AVERAGE=avg, run=r,
                            setup=SETUP_RUNS, uniform_e=FFT_UNIFORM_E)
        A_ = np.sqrt(res_['power'].isel(frame=0))                     # |FFT| (mean over shots, or of the mean frame)
        if FFTM_NORM == 'dc':
            A_ = A_ / float(A_.sel(freq_1=0, freq_2=0, method='nearest'))
        acc.append(A_)
    fftm[avg] = sum(acc) / len(acc)
    epp_ = res_['power'].attrs.get('eV_per_px')
kt = H_EVFS / epp_ if epp_ else H_EVFS                                 # fs per unit of f2

fig, axs = plt.subplots(1, 2, figsize=(16, 6.5), layout='constrained', sharey=True)
for ax, (avg, A) in zip(axs, fftm.items()):
    A = A.sel(freq_1=slice(-FFTM_FMAX, FFTM_FMAX))
    t = A['freq_2'].values * kt
    L = np.log10(A.values + float(A.max()) * 1e-9)
    im = ax.pcolormesh(t, A['freq_1'].values, L, cmap='viridis', shading='nearest',
                       vmin=np.percentile(L, 5), vmax=L.max())
    fig.colorbar(im, ax=ax, label='log10 mean |FFT|')
    for s in (+1, -1):                                                 # FY_BAND and its mirror (the -1 order)
        for y in FY_BAND:
            ax.axhline(s * y, color='w', lw=0.7, ls='--')
    t0, t1 = SB_FILTER_T
    ax.plot([t0, t1, t1, t0, t0], [FY_BAND[0], FY_BAND[0], FY_BAND[1], FY_BAND[1], FY_BAND[0]], 'r-', lw=1,
            label=f'SB_FILTER_T {SB_FILTER_T} fs x FY_BAND {FY_BAND}')
    b0, b1 = SB_BOX['t']; c0, c1 = SB_BOX['f1']
    ax.plot([b0, b1, b1, b0, b0], [c0, c0, c1, c1, c0], 'm:', lw=1, label=f'SB_BOX (fit) {SB_BOX}')
    ax.set(xlabel='time along the energy axis (fs)', title=f'{avg}: mean over {len(FFT_RUNS)} runs, '
           f'region {FFT_REGION}, {FFT_E_RANGE} eV')
    ax.legend(fontsize=7, loc='lower left')
axs[0].set_ylabel('f1 along marana_dim_1 (cycles/px)')
fig.suptitle('mean |FFT| over all runs: ' + ', '.join(map(str, FFT_RUNS)), fontsize=10)
plt.show()
