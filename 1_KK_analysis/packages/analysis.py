"""analysis.py -- the expensive steps of 02_analysis.ipynb, cached on GPFS, and the full-data SLURM job.

    import analysis as an
    an.set_chunk(500)                                   # loading cell: quick look on the first 500 shots per run
    an.publish('shots', region=REGION, shots=SHOTS)     # each cell: its code + settings -> db/analysis/state.json,
                                                        # then (re)submit the full-data job (an.schedule)
    img, title = an.shot_image(run, da, None, SETUP_RUNS)   # all shots if cached, else the chunk

Chunk mode: a step over "all shots" uses all shots if that result is cached, otherwise the first CHUNK shots
(its own cache entry). Changing a setting -> new cache keys -> chunks again until the job has run.
The job (full_job.py, SLURM partition upex, one node) reruns the published cells in notebook order with all shots
(+ the pool runs: other pressures with the same 0 mbar run), which fills the caches, and saves every figure to
db/plots/analysis/<date_time>/ (`python tools/vsbridge.py watch` pulls the newest session to the local db/plots).
Rerunning the cells afterwards reads all-shot results in seconds and adds the pool runs (ADD_POOL).

Caches (db/): shot_frames/, fft_abs/, phase_sums/, plus those of energy_cal / marana (marana_mean/, run_coords/,
run_sums_ibin/). Key: run, rows, columns, angle, dark, shots (+ the step's own settings).
"""
import json
import os
import pathlib
import socket
import sys
import time

import numpy as np
import xarray as xr

import paths
import marana
import energy_cal as ec

D1, D2 = 'marana_dim_1', 'marana_dim_2'
ADIR = paths.DB / 'analysis'
STATE = ADIR / 'state.json'                 # settings published by the notebook cells
JOB = ADIR / 'job.json'                     # the submitted full-data job: id, signature
DONE = ADIR / 'job_done.json'               # the last finished job: signature, ok, runs, plots folder
JOB_PARTITION, JOB_TIME, JOB_DELAY = 'upex', '04:00:00', 60
LOCK_MAX_AGE = 3 * 3600                     # s: an older .lock is stale (crashed process)
SECTIONS = ('load', 'axes', 'shots', 'fft_fn', 'fft_show', 'fft', 'sb_fit', 'phase', 'phase_diff', 'kk', 'kk_od')   # notebook order
FULL = os.environ.get('AN_FULL') == '1'     # inside the job: always all shots, nothing published / submitted
CHUNK = globals().get('CHUNK')               # quick-look shots per run (set_chunk); None: all; kept on reload


def set_chunk(n):
    """Chunk mode: steps over all shots use the first n shots unless the all-shot result is cached."""
    global CHUNK
    CHUNK = None if FULL or not n else int(n)


def _chunk(f, full_file):
    """f = None (all shots) in chunk mode: stays None if `full_file` exists, else the first CHUNK shots."""
    if f is None and CHUNK and not (full_file is not None and full_file.exists()):
        return slice(0, CHUNK)
    return f


# --- settings <-> JSON ------------------------------------------------------------------------------------------------

def _enc(x):
    if isinstance(x, slice):
        return {'__slice__': [x.start, x.stop, x.step]}
    if isinstance(x, dict):
        return {str(k): _enc(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_enc(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def _dec(x):
    if isinstance(x, dict):
        if '__slice__' in x:
            return slice(*x['__slice__'])
        return {k: _dec(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_dec(v) for v in x]
    return x


def _write_json(f, obj):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f'{f.name}.tmp{os.getpid()}')
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, f)


def read_state():
    try:
        return _dec(json.loads(STATE.read_text()))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _cell_source():
    try:
        return get_ipython().user_ns['In'][-1]                         # noqa: F821  (the cell being run)
    except Exception:                                                  # noqa
        return None


def publish(section, **settings):
    """Store the code of the running cell and its settings as notebook step `section` (SECTIONS) and, except
    for the loading cell, (re)submit the full-data job. Nothing inside the job."""
    if FULL:
        return
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    src = _cell_source()
    new = _enc(settings)
    changed = st.get(section) != new or (src and st.get('cells', {}).get(section) != src)
    if changed:
        st[section] = new
        if src:
            st.setdefault('cells', {})[section] = src
        st.setdefault('_time', {})[section] = time.time()
        _write_json(STATE, st)
    if section != 'load':
        schedule()


# --- keys and the cache helper ----------------------------------------------------------------------------------------

def spec(f):
    """File-name tag of a shot selection: None = all shots, int = one shot, slice = these shots."""
    if f is None:
        return 'all'
    if isinstance(f, (int, np.integer)):
        return f'shot{int(f)}'
    return f's{f.start}-{f.stop}-{f.step}'


def base_key(run, setup, region, uniform_e=False, cols=None):
    """run, rows of the region, ROI columns, angle, dark (+ _uniE: uniform energy grid). cols: the columns of a cut
    along marana_dim_2 / photon_energy (da.attrs['cols'], set by the notebook's fft_crop), else the ROI columns."""
    rows, c = setup['regions'][region], setup['roi'][D2]
    c2 = cols if cols else f'{c.start}-{c.stop - 1}'
    return (f'{int(run)}_d1-{rows.start}-{rows.stop - 1}_d2-{c2}'
            f'_a{setup["angle"]:.4f}_dark{setup["dark"]}{"_uniE" if uniform_e else ""}')


def _lock(file):
    return file.with_name(file.name + '.lock')


def _locked(file):
    lk = _lock(file)
    try:
        return time.time() - lk.stat().st_mtime < LOCK_MAX_AGE
    except FileNotFoundError:
        return False


def _cached(file, compute, recompute=False, who='notebook'):
    """dict of arrays from ``file`` (npz), or compute() -> dict, saved atomically. While one side computes, a .lock
    tells the other one to wait for the file instead of computing it too."""
    if not recompute:
        if not file.exists() and _locked(file):
            print(f'  waiting for the other process (job / notebook): {file.name}', flush=True)
            while _locked(file) and not file.exists():
                time.sleep(2)
        if file.exists():
            with np.load(file) as z:
                return {k: z[k] for k in z.files}
    file.parent.mkdir(parents=True, exist_ok=True)
    lk = _lock(file)
    lk.write_text(f'{who} {socket.gethostname()} {os.getpid()}')
    try:
        out = compute()
        tmp = file.with_name(f'{file.stem}.tmp{os.getpid()}.npz')
        np.savez(tmp, **out)
        os.replace(tmp, file)
    finally:
        lk.unlink(missing_ok=True)
    return out


def _pickle_by_value():
    import cloudpickle                                                 # dask workers cannot import packages/
    cloudpickle.register_pickle_by_value(sys.modules[__name__])


# --- data -------------------------------------------------------------------------------------------------------------

def region_da(ds, name):
    """One region of a load_run Dataset as (train_id, marana_dim_1, marana_dim_2), with photon_energy and the
    per-train coords; attrs run, bg, region, settings."""
    da = ds[name].rename({f'{D1}_{name}': D1})
    da.attrs.update(run=ds.attrs['run'], bg=ds.attrs['dark'], region=name, settings=ds.attrs.get('settings', ''))
    return da


def uniform(da, cal):
    """da on a uniform photon-energy grid (ec.to_uniform)."""
    return ec.to_uniform(da.drop_vars('wavelength_nm', errors='ignore'), cal)


def _select(da, f):
    return da if f is None else da.isel(train_id=f)


# --- 1) images: mean over shots or one shot ---------------------------------------------------------------------------

SHOT_DIR = paths.DB / 'shot_frames'


def shot_file(run, setup, region, f, uniform_e=False, cols=None):
    return SHOT_DIR / f'{base_key(run, setup, region, uniform_e, cols)}_{spec(f)}.npz'


def shot_image(run, da, f, setup, uniform_e=False, recompute=False, who='notebook'):
    """2D image (numpy) of ``da`` (one region of ``run``) for a selection f (None: mean over all shots, slice: mean
    over these, int: that shot) and its title; cached in db/shot_frames/."""
    region = da.attrs.get('region')
    cols = da.attrs.get('cols')                                       # a cut along energy: its own cache entry
    f = _chunk(f, shot_file(run, setup, region, None, uniform_e, cols))
    chunk = f is not None and CHUNK and isinstance(f, slice) and f == slice(0, CHUNK)

    def compute():
        if f is None or isinstance(f, slice):
            sub = _select(da, f)
            img = sub.astype('float32').mean('train_id').compute().values
            return dict(img=img, title=f'mean of {sub.sizes["train_id"]} shots{" (chunk)" if chunk else ""}')
        one = da.isel(train_id=int(f))
        return dict(img=one.astype('float32').compute().values, title=f'shot {int(f)} (train_id {int(one.train_id)})')

    z = _cached(shot_file(run, setup, region, f, uniform_e, cols), compute, recompute, who)
    return z['img'], str(z['title'])


# --- 2) 2D FFT --------------------------------------------------------------------------------------------------------

FFT_DIR = paths.DB / 'fft_abs'


def _abs_sum(block, win, s, sub_mean):
    """Worker: sum over the shots of a chunk of |FFT2((shot [- mean]) x Hann)| (numpy only)."""
    b = np.nan_to_num(np.asarray(block, 'float32'))
    if sub_mean:
        b = b - (b * win).sum((1, 2), keepdims=True) / win.sum()
    return np.abs(np.fft.fft2(b * win, s=s)).sum(0)[None]


def _pad(n1, n2, pad_pow2):
    return tuple(int(2 ** np.ceil(np.log2(n))) for n in (n1, n2)) if pad_pow2 else (n1, n2)


def fft_file(run, setup, region, f, shape, sub_mean, uniform_e=False, cols=None):
    return FFT_DIR / (f'{base_key(run, setup, region, uniform_e, cols)}_{spec(f)}_m{shape[0]}x{shape[1]}'
                      f'{"_submean" if sub_mean else ""}.npz')


def fft_abs_mean(run, da, f, setup, pad_pow2=False, sub_mean=False, uniform_e=False, recompute=False,
                 who='notebook'):
    """mean |FFT2(shot x Hann)| over the shots f (None / slice) of da, unshifted order; cached in db/fft_abs/."""
    d1, d2 = da.dims[-2:]
    n1, n2 = da.sizes[d1], da.sizes[d2]
    m = _pad(n1, n2, pad_pow2)
    win = np.outer(np.hanning(n1), np.hanning(n2)).astype('float32')
    f = _chunk(f, fft_file(run, setup, da.attrs.get('region'), None, m, sub_mean, uniform_e, da.attrs.get('cols')))

    def compute():
        _pickle_by_value()
        sub = _select(da, f)
        x = sub.astype('float32').data.rechunk({1: -1, 2: -1})
        asum = x.map_blocks(_abs_sum, win, m, sub_mean, dtype='float64',
                            chunks=((1,) * x.numblocks[0], (m[0],), (m[1],))).sum(0)
        return dict(A=asum.compute() / sub.sizes['train_id'], n=sub.sizes['train_id'])

    z = _cached(fft_file(run, setup, da.attrs.get('region'), f, m, sub_mean, uniform_e, da.attrs.get('cols')), compute,
                recompute, who)
    return z['A'], int(z['n'])


def hann_fft2(da, FRAMES=None, SUBTRACT_MEAN=False, PAD_POW2=True, AVERAGE='incoherent', run=None, setup=None,
              uniform_e=False, recompute=False):
    """Hann-windowed 2D FFT of single shots (or means) of a (train_id, marana_dim_1, marana_dim_2) DataArray.

    FRAMES:        int (one shot), slice (these shots), None (all shots), or a list (one row each).
    AVERAGE:       for slice / None: 'incoherent' = mean(|FFT|) over the single shots (fringes that move from shot
                   to shot stay visible); 'coherent' = |mean(FFT)| = |FFT of the mean frame| (noise averages down).
    SUBTRACT_MEAN: subtract the window-weighted mean before windowing (removes the big peak at frequency 0).
    PAD_POW2:      zero-pad each axis to the next power of 2 (finer frequency grid; no new information).
    run, setup:    given: the images and mean |FFT| come from / go to the caches (shot_frames/, fft_abs/);
                   uniform_e: da is on the uniform energy grid (part of the key).

    Returns dict:
      shot     (frame, dim_1, dim_2)   the frames as selected (NaN -> 0)
      windowed (frame, dim_1, dim_2)   (frame - mean) * Hann window
      power    (frame, freq_1, freq_2) squared amplitude: mean(|FFT|)^2 (incoherent) or |mean(FFT)|^2 (coherent),
               frequency 0 in the centre; frequencies in cycles per unit of the
               axis: cycles / px, or cycles / eV if the energy axis is photon_energy (ec.to_uniform)
      titles   one title per frame
    """
    d1, d2 = da.dims[-2:]
    sel = list(FRAMES) if isinstance(FRAMES, (list, tuple)) else [FRAMES]
    n1, n2 = da.sizes[d1], da.sizes[d2]
    m1, m2 = _pad(n1, n2, PAD_POW2)
    win = np.outer(np.hanning(n1), np.hanning(n2)).astype('float32')
    cache = run is not None and setup is not None and 'train_id' in da.dims

    def window(a):                                                     # (frame - mean) x Hann
        if SUBTRACT_MEAN:
            a = a - (a * win).sum((-2, -1), keepdims=True) / win.sum()
        return a * win

    def image(f):
        if cache:
            img, t = shot_image(run, da, f, setup, uniform_e, recompute)
            return np.nan_to_num(img), t
        if 'train_id' not in da.dims:
            return np.nan_to_num(da.astype('float32').compute().values), '2D frame'
        if isinstance(f, (int, np.integer)):
            one = da.isel(train_id=int(f))
            return (np.nan_to_num(one.astype('float32').compute().values),
                    f'shot {int(f)} (train_id {int(one.train_id)})')
        sub = _select(da, f)
        return np.nan_to_num(sub.astype('float32').mean('train_id').compute().values), f'mean of {sub.sizes["train_id"]}'

    imgs, wins, powers, titles = [], [], [], []
    for f in sel:
        a, t = image(f)
        if 'train_id' in da.dims and not isinstance(f, (int, np.integer)) and AVERAGE == 'incoherent':
            if cache:
                A, ns = fft_abs_mean(run, da, f, setup, PAD_POW2, SUBTRACT_MEAN, uniform_e, recompute)
            else:
                _pickle_by_value()
                sub = _select(da, f); ns = sub.sizes['train_id']
                x = sub.astype('float32').data.rechunk({1: -1, 2: -1})
                A = x.map_blocks(_abs_sum, win, (m1, m2), SUBTRACT_MEAN, dtype='float64',
                                 chunks=((1,) * x.numblocks[0], (m1,), (m2,))).sum(0).compute() / ns
            P = A ** 2
            t = f'incoherent: mean(|FFT|) of {ns} shots'
        else:
            P = np.abs(np.fft.fft2(window(a), s=(m1, m2))) ** 2
            if 'train_id' in da.dims and not isinstance(f, (int, np.integer)):
                t = f'coherent: |FFT of the {t}|'
        imgs.append(a); wins.append(window(a)); powers.append(np.fft.fftshift(P))
        titles.append(t)
    shot, windowed = np.stack(imgs), np.stack(wins)
    power = np.stack(powers).astype('float32')
    step = lambda d: float(np.median(np.diff(da[d].values))) if da.sizes[d] > 1 else 1.0
    dx1, dx2 = step(d1), step(d2)                                    # 1 px, or dE (eV) on a uniform energy grid
    f1 = np.fft.fftshift(np.fft.fftfreq(m1, d=dx1))                  # cycles / unit along dim_1
    f2 = np.fft.fftshift(np.fft.fftfreq(m2, d=dx2))                  # cycles / unit along dim_2

    frame = np.arange(len(sel))
    xy = {'frame': frame, d1: da[d1].values, d2: da[d2].values}
    if d2 != 'photon_energy' and 'photon_energy' in da.coords and da['photon_energy'].dims == (d2,):
        xy['photon_energy'] = (d2, da['photon_energy'].values)
    return dict(
        shot=xr.DataArray(shot, dims=('frame', d1, d2), coords=xy),
        windowed=xr.DataArray(windowed, dims=('frame', d1, d2), coords=xy),
        power=xr.DataArray(power, dims=('frame', 'freq_1', 'freq_2'),
                           coords={'frame': frame, 'freq_1': f1, 'freq_2': f2},
                           attrs={'pad': (m1, m2), 'roi_shape': (n1, n2), 'step': (dx1, dx2), 'average': AVERAGE,
                                  'unit': (d1, 'eV' if d2 == 'photon_energy' else 'px'),
                                  # pixel axis with a calibration: mean |dE/dpx| (eV/px) for an approximate time axis
                                  'eV_per_px': (float(np.abs(np.median(np.diff(da['photon_energy'].values))))
                                                if d2 != 'photon_energy' and 'photon_energy' in da.coords
                                                and da['photon_energy'].dims == (d2,) else None)}),
        titles=titles)


# --- 3) band-pass phase retrieval -------------------------------------------------------------------------------------

PHASE_DIR = paths.DB / 'phase_sums'


def _taper(f, lo, hi, taper):
    """Window over [lo, hi], 0 outside. 'hann': Hann across the whole range; 'hard': 1 inside;
    'tukey<a>' (e.g. 'tukey0.2'): flat top, cosine edges over the fraction a of the range (a/2 on each side)."""
    inside = (f >= lo) & (f <= hi)
    if taper == 'hard':
        return inside.astype(float)
    if isinstance(taper, str) and taper.startswith('tukey'):
        e = 0.5 * float(taper[5:]) * (hi - lo)                       # edge width on each side
        if e <= 0:
            return inside.astype(float)
        w = np.ones_like(np.asarray(f, float))
        a, b = f < lo + e, f > hi - e
        w = np.where(a, 0.5 * (1 - np.cos(np.pi * (f - lo) / e)), w)
        w = np.where(b, 0.5 * (1 - np.cos(np.pi * (hi - f) / e)), w)
        return np.where(inside, w, 0.0)
    return np.where(inside, 0.5 * (1 - np.cos(2 * np.pi * (f - lo) / (hi - lo))), 0.0)


def band_filter(n1, n2, dx1, band, f2_range=None, dx2=1.0, taper='hann'):
    """Fourier filter of the sideband, unshifted FFT order, shape (n1, n2).
    band (lo, hi): positive frequencies along dim_1 (cycles/unit). f2_range None: ALL frequencies along dim_2 kept
    (the whole delay row); (lo, hi): only those along dim_2 (a box around the sideband). taper 'hann': Hann window
    across each kept range (soft edges, as before), 'hard': 1 inside, 0 outside, 'tukey<a>': flat top with cosine
    edges over the fraction a of each range."""
    w1 = _taper(np.fft.fftfreq(n1, d=dx1), band[0], band[1], taper)
    if f2_range is None:
        w2 = np.ones(n2)
    else:
        a, b = sorted(f2_range)
        w2 = _taper(np.fft.fftfreq(n2, d=dx2), a, b, taper)
    return np.outer(w1, w2)


def filter_tag(f2_range=None, taper='hann'):
    """File-name tag of a filter other than the default (whole row, Hann)."""
    t = '' if f2_range is None else f'_f2-{min(f2_range):.5f}-{max(f2_range):.5f}'
    return t + ('' if taper == 'hann' else f'_{taper}')


def _bp_block(block, win, H, demod):
    """Worker: one chunk of shots -> sum |FFT x H| (cut spectrum, incoherent), sum c, sum of c with the
    per-shot common phase removed; c = iFFT(FFT(shot x Hann) x H) x demodulation (numpy only)."""
    b = np.nan_to_num(np.asarray(block, 'float32'))
    A = np.zeros(b.shape[1:]); Cc = np.zeros(b.shape[1:], complex); Cp = np.zeros(b.shape[1:], complex)
    for k in range(0, len(b), 32):                                     # 32 shots at a time (memory)
        FH = np.fft.fft2(b[k:k + 32] * win) * H
        c = np.fft.ifft2(FH) * demod
        S = c.sum((1, 2))                                              # common phase of each shot
        rot = np.conj(S) / np.maximum(np.abs(S), 1e-30)
        A += np.abs(FH).sum(0); Cc += c.sum(0); Cp += (c * rot[:, None, None]).sum(0)
    return A, Cc, Cp, len(b)


def peak_in_band(power, f1, f2, band):
    """(f1, f2) of the maximum of a (fftshifted) power map inside the band (positive f1), refined by the centroid
    of the 3 x 3 neighbourhood."""
    k = np.where((f1 >= band[0]) & (f1 <= band[1]))[0]
    P, g1 = power[k], f1[k]
    i, j = np.unravel_index(int(np.nanargmax(P)), P.shape)
    sl1, sl2 = slice(max(i - 1, 0), i + 2), slice(max(j - 1, 0), j + 2)
    w = P[sl1, sl2]
    return float((w.sum(1) * g1[sl1]).sum() / w.sum()), float((w.sum(0) * f2[sl2]).sum() / w.sum())


def sideband(run, da, setup, band, uniform_e=False, recompute=False, who='notebook'):
    """Sideband position (f1, f2) in cycles/unit: maximum inside `band` of |FFT(mean frame x Hann)|^2, the mean
    frame over all shots (cached, shot_image)."""
    d1, d2 = da.dims[-2:]
    img, _ = shot_image(run, da, None, setup, uniform_e, recompute, who)
    img = np.nan_to_num(img)
    n1, n2 = img.shape
    dx1 = float(np.median(np.diff(da[d1].values))); dx2 = float(np.median(np.diff(da[d2].values)))
    P = np.fft.fftshift(np.abs(np.fft.fft2(img * np.outer(np.hanning(n1), np.hanning(n2)))) ** 2)
    return peak_in_band(P, np.fft.fftshift(np.fft.fftfreq(n1, dx1)), np.fft.fftshift(np.fft.fftfreq(n2, dx2)), band)


def phase_file(run, setup, region, band, frames, f1, uniform_e=False, cols=None, ftag=''):
    return PHASE_DIR / (f'{base_key(run, setup, region, uniform_e, cols)}_band{band[0]:g}-{band[1]:g}_{spec(frames)}'
                        f'_sb{f1:.5f}{ftag}.npz')


def phase_sums(run, da, setup, band, frames=None, uniform_e=False, recompute=False, who='notebook', f2_range=None,
               taper='hann'):
    """One pass over the shots `frames` of da: per shot FFT(shot x Hann) x band filter -> inverse FFT -> carrier
    along dim_1 removed (sideband f1) -> c(y, E). Returns dict A (mean |FFT x H|, unshifted), C (coherent mean of c),
    Cp (mean of c with each shot's common phase removed), ns, sideband (f1, f2), dx (dx1, dx2). The delay ramp
    along dim_2 (f2) is NOT applied: multiply by exp(-2 pi i f2 x) afterwards (the same factor for every shot).
    Cached in db/phase_sums/ (key: run, rows, columns, angle, dark, band, shots, f1)."""
    d1, d2 = da.dims[-2:]
    n1, n2 = da.sizes[d1], da.sizes[d2]
    dx1 = float(np.median(np.diff(da[d1].values))); dx2 = float(np.median(np.diff(da[d2].values)))
    f1, f2 = sideband(run, da, setup, band, uniform_e, recompute=False, who=who)
    cols = da.attrs.get('cols')
    ftag = filter_tag(f2_range, taper)                                # filter other than whole row + Hann
    frames = _chunk(frames, phase_file(run, setup, da.attrs.get('region'), band, None, f1, uniform_e, cols, ftag))

    def compute():
        _pickle_by_value()
        import dask
        sub = _select(da, frames)
        win = np.outer(np.hanning(n1), np.hanning(n2)).astype('float32')
        H = band_filter(n1, n2, dx1, band, f2_range, dx2, taper)
        demod = np.exp(-2j * np.pi * f1 * np.arange(n1)[:, None] * dx1) * np.ones((1, n2))   # carrier only
        x = sub.astype('float32').data.rechunk({1: -1, 2: -1})
        parts = dask.compute(*[dask.delayed(_bp_block)(b, win, H, demod) for b in x.to_delayed().ravel()])
        ns = sum(p[3] for p in parts)
        return dict(A=sum(p[0] for p in parts) / ns, C=sum(p[1] for p in parts) / ns,
                    Cp=sum(p[2] for p in parts) / ns, ns=ns)

    z = _cached(phase_file(run, setup, da.attrs.get('region'), band, frames, f1, uniform_e, cols, ftag), compute, recompute,
                who)
    return dict(A=z['A'], C=z['C'], Cp=z['Cp'], ns=int(z['ns']), sideband=(f1, f2), dx=(dx1, dx2))


def delay_ramp(n2, dx2, f2):
    """exp(-2 pi i f2 x) along dim_2: removes the linear spectral phase of the sideband delay."""
    return np.exp(-2j * np.pi * f2 * np.arange(n2)[None, :] * dx2)


# --- 4) KK: intensity-binned sums (energy_cal) -------------------------------------------------------------------------

def ibin_dir(run, setup, n_blocks, skip=None, edges=None):
    """The cache folder of ec.intensity_sums over all shots (same rule)."""
    skip = ec.SKIP if skip is None else skip
    edges = ec.I_EDGES if edges is None else np.asarray(edges, float)
    rr = setup['regions']['reference']
    d = ec._sums_dir(run, setup, skip)
    return d.parent.parent / 'run_sums_ibin' / (f'{d.name}_ref{rr.start}-{rr.stop}_b{n_blocks}'
                                                 f'_e{len(edges)}-{edges[0]:g}-{edges[-1]:g}')


def intensity_sums(run, setup, n_blocks=4, recompute=False):
    """ec.intensity_sums over all shots if cached (or in the full job), else over the first CHUNK shots."""
    if CHUNK and not recompute and not (ibin_dir(run, setup, n_blocks) / 'meta.json').exists():
        return ec.intensity_sums(run, setup, n_blocks, n_trains=CHUNK)
    return ec.intensity_sums(run, setup, n_blocks, recompute=recompute)


# --- the series: other pressures with the same 0 mbar run -------------------------------------------------------------

def pool_pairs(pairs, rt=None):
    """(gas run, 0 mbar run) of the other signal runs whose logbook note names one of the 0 mbar runs of ``pairs``
    (run table bg_runs_logbook) and that have the same dark, sorted by pressure. (Not the automatic no-gas reference:
    it also matches e.g. 58445, taken after a camera setting change.)"""
    import runtable
    rt = runtable.load() if rt is None else rt
    rt = rt.reset_index() if 'run' not in rt.columns else rt
    have = {int(g) for g, _ in pairs}
    out = []
    for v in dict.fromkeys(int(v) for _, v in pairs):
        rv = rt[rt.run == v]
        dark = rv.dark_runs_auto.iloc[0] if len(rv) else None
        for _, row in rt[(rt.type == 'signal') & (~rt.run.isin(have))].iterrows():
            note = str(row.get('bg_runs_logbook', ''))                 # the logbook names the 0 mbar run
            if str(v) in note and (dark is None or str(row.dark_runs_auto) == str(dark)):
                out.append((int(row.run), v, float(row.pressure_measured_mbar)))
                have.add(int(row.run))
    return [(g, v) for g, v, _ in sorted(out, key=lambda t: t[2])]


def pool_ready(pool):
    """Pool pairs to add to PAIRS: in the full job all of them; in the notebook those the last finished job computed
    under the current settings (their results are all cached)."""
    if FULL:
        return list(pool)
    done = _read_json(DONE)
    if done.get('sig') != state_sig():
        return []
    runs = set(done.get('runs') or [])
    return [p for p in pool if p[0] in runs and p[1] in runs]


# --- the full-data SLURM job ------------------------------------------------------------------------------------------

def _read_json(f):
    try:
        return json.loads(f.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def state_sig(state=None):
    """Hash of the published cells (code + settings): the job of this signature makes the full-data plots."""
    import hashlib
    st = read_state() if state is None else state
    st = {k: v for k, v in st.items() if k != '_time'}
    return hashlib.sha1(json.dumps(_enc(st), sort_keys=True).encode()).hexdigest()[:12]


def _squeue(jid):
    import subprocess
    if not jid:
        return ''
    r = subprocess.run(['squeue', '-h', '-j', str(jid), '-o', '%T'], capture_output=True, text=True)
    return r.stdout.strip()


def schedule(delay=JOB_DELAY):
    """Submit the full-data job for the current state (or keep the one already queued for it). A job of older
    settings that is queued or running is cancelled. The job starts `delay` s later, so that running the next cells
    replaces it instead of starting one per cell."""
    import subprocess
    if FULL or not STATE.exists():
        return None
    sig = state_sig()
    job, done = _read_json(JOB), _read_json(DONE)
    if done.get('sig') == sig and done.get('ok'):
        return None                                                    # full data of these settings: done
    q = _squeue(job.get('id'))
    if job.get('sig') == sig and q in ('PENDING', 'RUNNING', 'CONFIGURING'):
        return job['id']
    if q in ('PENDING', 'RUNNING', 'CONFIGURING'):
        subprocess.run(['scancel', str(job['id'])], capture_output=True)
    script = paths.PROJECT / '1_KK_analysis' / 'full_job.py'
    r = subprocess.run(['sbatch', '--parsable', f'--partition={JOB_PARTITION}', '--nodes=1', '--exclusive',
                        f'--time={JOB_TIME}', '--job-name=kk_full', f'--begin=now+{int(delay)}',
                        f'--output={ADIR}/job-%j.log', f'--chdir={script.parent}',
                        '--wrap', f'{sys.executable} {script} {sig}'], capture_output=True, text=True)
    if r.returncode != 0:
        print(f'full-data job NOT submitted: {r.stderr.strip()[:300]}')
        return None
    jid = r.stdout.strip().split(';')[0]
    _write_json(JOB, dict(id=jid, sig=sig, submitted=time.time()))
    return jid


def cancel():
    """Cancel the queued / running full-data job."""
    import subprocess
    job = _read_json(JOB)
    if _squeue(job.get('id')):
        subprocess.run(['scancel', str(job['id'])], capture_output=True)
        print(f'job {job["id"]} cancelled')


def status():
    """One line: chunk / full data for the current settings, and the job."""
    sig, job, done = state_sig(), _read_json(JOB), _read_json(DONE)
    if done.get('sig') == sig and done.get('ok'):
        print(f'full data ready for these settings (job {done.get("id")}, '
              f'{time.strftime("%H:%M", time.localtime(done["finished"]))}; plots {done.get("plots")})')
        return
    q = _squeue(job.get('id')) if job.get('sig') == sig else ''
    mode = f'chunk mode: first {CHUNK} shots per run where the full result is not cached' if CHUNK else 'all shots'
    if q:
        print(f'{mode}; full-data job {job["id"]} {q.lower()} (log db/analysis/job-{job["id"]}.log)')
    elif done.get('sig') == sig:
        print(f'{mode}; the full-data job {done.get("id")} FAILED in {done.get("section")}: see its log')
    else:
        print(f'{mode}; the full-data job is submitted when the next cell runs')


# --- precompute job for a run series (notebooks 01 / 02: "load all" -> "submit") ---------------------------------------

def series_file(name):
    return ADIR / f'series_{name}.json'


def submit_series(name, runs, dark=None, setup=None, delay=0, time_limit='04:00:00'):
    """Submit (sbatch, partition upex, one node) series_job.py for ``runs``: per run the Marana mean frame over all
    shots (marana.mean_frame, db/marana_mean/); with ``setup`` (ec.make_setup dict, its dark used) also
    ec.intensity_sums (KK) and pressure.pressure_sums; one PNG per run (mean - dark) in db/plots/series/<name>/.
    ``dark``: mean frame of this dark run too (if no setup). Result: db/analysis/series_<name>_done.json.
    Returns the job id (None if not submitted)."""
    import subprocess
    spec = dict(name=name, runs=[int(r) for r in runs], dark=None if dark is None else int(dark),
                setup=None if setup is None else _enc(setup), submitted=time.time())
    _write_json(series_file(name), spec)
    script = paths.PROJECT / '1_KK_analysis' / 'series_job.py'
    r = subprocess.run(['sbatch', '--parsable', f'--partition={JOB_PARTITION}', '--nodes=1', '--exclusive',
                        f'--time={time_limit}', f'--job-name=kk_series_{name}', f'--begin=now+{int(delay)}',
                        f'--output={ADIR}/series_{name}-%j.log', f'--chdir={script.parent}',
                        '--wrap', f'{sys.executable} {script} {series_file(name)}'], capture_output=True, text=True)
    if r.returncode != 0:
        print(f'series job NOT submitted: {r.stderr.strip()[:300]}')
        return None
    jid = r.stdout.strip().split(';')[0]
    spec['id'] = jid
    _write_json(series_file(name), spec)
    print(f'series {name}: job {jid} submitted for {len(spec["runs"])} runs (log db/analysis/series_{name}-{jid}.log)')
    return jid


def series_status(name):
    """One line per run: done / failed / pending, from db/analysis/series_<name>_done.json, and the job state."""
    spec, done = _read_json(series_file(name)), _read_json(ADIR / f'series_{name}_done.json')
    q = _squeue(spec.get('id'))
    print(f'series {name}: job {spec.get("id")} {q.lower() or "not in the queue"}; '
          f'{len(done.get("ok", []))} / {len(spec.get("runs", []))} runs done'
          + (f', failed: {done["failed"]}' if done.get('failed') else '')
          + (f'; plots {done["plots"]}' if done.get('plots') else ''))
    return done
