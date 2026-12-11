# REPLACES cell fft2use of 02_analysis.ipynb (only the filter lines FY_BAND, SB_FILTER_T, SB_FILTER_TAPER changed)
FFT_RUNS = RUNS              # runs to transform (one figure each), e.g. [58402]
FFT_REGION = 'between'            # region for the FFT: 'signal', 'between', 'reference' (REGION: the one loaded above)
FFT_FRAMES = [
    None,                    # all shots of the run
    # slice(100, 300),       # these shots
    # 132,                   # single shot
]
# FFT_AVERAGE = 'incoherent'   # 'incoherent': mean(|FFT|) over the shots; 'coherent': |mean(FFT)| (= FFT of the mean frame)
FFT_AVERAGE = 'coherent'        # 'power': FFT of every shot, mean |FFT|^2 (incoherent); 'coherent': FFT of the mean frame
FY_BAND = (0.14, 0.22)       # band-pass along marana_dim_1 (cycles/px) around the +1 sideband (0.18); with 'tukey0.2'
                             # flat 0.148-0.212 (the +1 peak is 2-3 bins wide, does not widen with gas; 10.12.)
FFT_ZOOM = 1.0               # show |frequency| <= FFT_ZOOM x Nyquist on both axes (1: full range)
FFT_UNIFORM_E = False        # True: energy axis resampled to a uniform photon-energy grid first (ec.to_uniform):
                             # frequency in cycles / eV <-> time; damps fringes near the pixel Nyquist (period < ~5 px)

FFT_E_RANGE = E_WIN          # photon-energy window (eV) of the Fourier analysis (this cell, band-pass phase, phase
                             # difference): the region is cut to it BEFORE the Hann window, so the window sits on
                             # the light instead of the middle of the ROI; None = the full ROI. KK keeps the full ROI.
FFT_SUBTRACT_MEAN = False    # True: the window-weighted mean is subtracted before the FFT (smaller peak at frequency
                             # 0 and its streaks in the |FFT| plot); the band-pass phase below does not depend on it
RECOMPUTE_FFT = False        # True: images and mean |FFT| computed anew (caches overwritten)
# sideband fit (next cell): 2D Gaussian on |FFT| inside SB_BOX, per run -> centre (f1, f2); mean over the runs =
# SB_SHIFT, the common carrier (spatial f1, delay ramp f2) for all runs
SB_BOX = dict(f1=(0.13, 0.23),        # cycles/px along marana_dim_1 (fringe frequency)
              t=(-150.0, 50.0))       # fs along the energy axis (where the response / delay is expected)
SB_GUESS = dict(f1=0.18, t=-33.0,     # start values: centre (cycles/px, fs)
                s1=0.01, st=20.0)     # widths (cycles/px, fs)
SB_FRAME = 0                 # which entry of FFT_FRAMES is fitted (0: the first, here all shots)
# Fourier filter of the phase retrieval (shown in the next cell, used by the band-pass phase cell):
SB_FILTER = 'box'            # 'row': the whole delay row = FY_BAND along f1, ALL delays kept (as before);
                             # 'box': only FY_BAND x SB_FILTER_T, the region around the sideband (higher delays = 0)
SB_FILTER_T = (-287.0, 213.0)  # 'box': delays kept (fs, along the energy axis); drawn as a box in the FFT plots below.
                             # t0 = -37 fs (SB_SHIFT); with 'tukey0.2' flat over t0 +- 200 fs, cosine edges to +-250:
                             # keeps the gas stretch of the sideband along t (above noise to ~ +-200 fs), 10.12.
SB_FILTER_TAPER = 'tukey0.2' # 'hann': Hann window across the kept range (soft edges, as before); 'hard': 1 inside,
                             # 0 outside; 'tukey<a>': flat top, cosine edges over the fraction a of each range (both
                             # axes). Everything outside the filter is set to 0.
an.publish('fft', region=FFT_REGION, frames=FFT_FRAMES, average=FFT_AVERAGE, uniform_e=FFT_UNIFORM_E,
           pad_pow2=False, e_range=FFT_E_RANGE, sub_mean=FFT_SUBTRACT_MEAN)


def fft_crop(da):
    """da cut along energy to FFT_E_RANGE (photon_energy coordinate); attrs['cols'] = the kept columns (own cache
    entries in analysis.py). Unchanged if FFT_E_RANGE is None."""
    if not FFT_E_RANGE:
        return da
    d2_ = da.dims[-1]
    E_ = np.asarray(da['photon_energy'].values, float)
    k_ = np.where((E_ >= min(FFT_E_RANGE)) & (E_ <= max(FFT_E_RANGE)))[0]
    out = da.isel({d2_: slice(int(k_.min()), int(k_.max()) + 1)})
    v_ = out[d2_].values
    out.attrs['cols'] = f'{v_[0]:g}-{v_[-1]:g}'
    return out


fft_res = {}
for r in FFT_RUNS:
    fft_da = sig_rois[r] if FFT_REGION == REGION else region_da(ds_runs[r], FFT_REGION)
    if FFT_UNIFORM_E:
        fft_da = an.uniform(fft_da, CAL)
    fft_da = fft_crop(fft_da)                                         # FFT_E_RANGE
    fft_res[r] = hann_fft2(fft_da, FFT_FRAMES, SUBTRACT_MEAN=FFT_SUBTRACT_MEAN, PAD_POW2=False, AVERAGE=FFT_AVERAGE,
                           run=r, setup=SETUP_RUNS, uniform_e=FFT_UNIFORM_E, recompute=RECOMPUTE_FFT)
    fft_res[r]['shot'].attrs.update(run=r, region=FFT_REGION)
    epp_ = fft_res[r]['power'].attrs.get('eV_per_px')
    kf_ = H_EVFS / epp_ if epp_ else H_EVFS                           # fs per unit of f2
    f2b_ = None if SB_FILTER != 'box' else (SB_FILTER_T[0] / kf_, SB_FILTER_T[1] / kf_)
    _ = show_hann_fft2(fft_res[r], FMAX=FFT_ZOOM, FY_BAND=FY_BAND, F2_BAND=f2b_)    # the filter: band or box
    plt.savefig(f'fft_run{r}_region{FFT_REGION}.png', dpi=200)
    plt.show()
    # break
