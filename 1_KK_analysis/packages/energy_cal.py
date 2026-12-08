"""energy_cal.py -- photon-energy calibration of the rotated Marana frame and loading runs with it.

After the rotation energy runs along marana_dim_2 (pixel px), space along marana_dim_1. Grating: the wavelength is
linear in the pixel,
    lambda(px) = lambda0 + k (px - PX0),   E = hc / lambda.

Workflow (notebook 01, section Calibration):
 0. SETUP = make_setup(angle, dark, roi, regions): total ROI of the rotated frame + regions along marana_dim_1
    (signal = through the gas, between, reference = past the gas). The angle is fixed with the calibration.
 1. run_sums(run, SETUP): ONE pass over the Marana frames of a run -> sums of the rotated ROI over the shots, row
    resolved, per undulator step and pass (the first SKIP shots after a change left out; saturated shots are KEPT
    and only counted).
    Cached in db/run_sums/; every choice of regions afterwards is a sum over rows (milliseconds).
 2. Undulator scans: centroid of the reference-region spectrum per (step, pass) vs the real undulator energy
    (logbook formula) -> undulator_points, preview fit fit_slope, maps step_maps.
 3. Lines: per line run T(px) = [sum signal / sum reference] / [the same of its 0 mbar run] (ratio of sums: the
    SASE spectrum of each shot drops out, whatever the undulator setting; a scan pools all its steps). Without a
    0 mbar run: -ln(signal / reference) - median (the arm transfer is smooth in px -> absorbed by the fit baseline).
    od_runs -> plot_lines (all runs in one plot, He lines where step 2 puts them) -> you assign the lines ->
    fit_line_positions (Lorentzian + linear baseline per run and line).
 4. fit_joint: one fit of k, lambda0 and the undulator offset dE (true = formula + dE) to the undulator points and
    the line positions together; plot_final.
 5. make_settings + save(NAME): setup + calibration + all metadata in db/energy_cal/<NAME>.json.
 6. load_run(run, NAME[, regions=, roi=, dark=, plot=True]): any run with these settings and the energy axis.
"""
import json
import sys
import time
import numpy as np
import pandas as pd
import xarray as xr

import marana

HC = 1239.84198                     # eV nm
D1, D2 = marana.DIMS                # space, energy (rotated frame)
PX0 = 1000.0                        # reference pixel of lambda(px)
SKIP = 5                            # shots dropped after each undulator change (undulator moving)
SAT_RAW = 16383                     # saturation of the raw counts: 16-bit HDR (stored / 4); 12-bit mode (Thu): 4095
SAT_FRAC = 0.95                     # raw >= SAT_FRAC x sat_raw counts as saturated
LIT_FRAC = 0.15                     # a pixel is lit where the summed spectrum > LIT_FRAC x its max

# He I 1s^2 -> 1snp 1P1 (NIST ASD), eV; IP = ionisation limit
HE_LINES = {'1s2p': 21.21802, '1s3p': 23.08702, '1s4p': 23.74207, '1s5p': 24.04581, '1s6p': 24.21074,
            '1s7p': 24.31016, '1s8p': 24.37465, 'IP': 24.58739}


# ============================================================================================== setup
def make_setup(angle, dark, roi, regions, sat_raw=SAT_RAW, name=''):
    """angle: total rotation (deg); dark: dark run; roi: total ROI dict(marana_dim_1=slice, marana_dim_2=slice) in
    the rotated frame; regions: dict(signal=, between=, reference=) slices along marana_dim_1 inside the ROI (each
    optional); sat_raw: saturation level of the raw counts. A region is loaded as {marana_dim_1: its slice,
    marana_dim_2: roi[marana_dim_2]}."""
    regions = marana.check_regions(regions, roi)
    return dict(name=name, angle=float(angle), dark=int(dark), roi={k: slice(v.start, v.stop) for k, v in roi.items()},
                regions=regions, sat_raw=int(sat_raw))


def region_roi(setup, region):
    """ROI dict of one region: its rows, the energy columns of the total ROI."""
    return {D1: setup['regions'][region], D2: setup['roi'][D2]}


def nominal_to_real(e_nominal):
    """Logbook fit of the undulator energy: nominal = 1.0445 real + 0.2482 (eV)."""
    return (np.asarray(e_nominal, float) - 0.2482) / 1.0445


# ============================================================================================== the energy axis
def wavelength(cal, px):
    return np.polyval(cal['coef_nm'], np.asarray(px, float) - cal['px0'])


def energy(cal, px):
    """Photon energy (eV) of pixel(s) ``px`` (marana_dim_2 of the rotated frame)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return HC / wavelength(cal, px)


def pixel(cal, e):
    """Pixel of photon energy ``e``."""
    k, lam0 = cal['coef_nm']
    with np.errstate(divide='ignore', invalid='ignore'):
        return cal['px0'] + (HC / np.asarray(e, float) - lam0) / k


def dispersion(cal, px):
    """dE/dpx (eV per pixel) at ``px``."""
    return float(energy(cal, px + 0.5) - energy(cal, px - 0.5))


def _cal(k, lam0):
    return dict(coef_nm=[float(k), float(lam0)], px0=PX0)


def energy_slice(cal, e_lo, e_hi):
    """Pixel slice of marana_dim_2 covering photon energies e_lo..e_hi (eV)."""
    p = np.sort(pixel(cal, [e_lo, e_hi]))
    return slice(int(np.floor(p[0])), int(np.ceil(p[1])) + 1)


# ============================================================================================== FAB access
def _fab():
    from fab.magic import config, beamtime, fl26tas  # noqa: F401
    return fl26tas


def per_train(run, name, train_id):
    """FAB channel ``name`` of ``run`` forward-filled onto ``train_id`` (first element of extra dims; slow channels
    are written only on change). NaN if the channel is missing."""
    try:
        da = getattr(_fab(), name).load(daq_run=int(run)).compute()
    except Exception as e:                                             # noqa
        print(f'run {run}: {name} not available ({type(e).__name__})')
        return np.full(len(train_id), np.nan)
    for d in [d for d in da.dims if d != 'train_id']:
        da = da.isel({d: 0})
    s = pd.Series(np.asarray(da.values, float), index=da.train_id.values).sort_index()
    s = s[~s.index.duplicated(keep='last')]
    return s.reindex(np.asarray(train_id), method='ffill').bfill().values


def train_info(run, tid, recompute=False):
    """Per-train undulator energy (nominal, eV), GMD (hall, first pulse) and target pressure (mbar) of ``run`` on
    the trains ``tid``. Three FAB channel reads (~15 s); cached in db/run_coords/run<run>.npz, recompute=True
    reads them anew and overwrites."""
    import os
    import paths
    f = paths.DB / 'run_coords' / f'run{int(run)}.npz'
    tid = np.asarray(tid)
    if f.exists() and not recompute:
        z = np.load(f)
        if np.array_equal(z['train_id'], tid):
            return dict(E_nominal=z['E_nominal'], gmd=z['gmd'], mbar=z['mbar'])
        idx = pd.Index(z['train_id'])                                  # other train selection: reindex if all known
        if idx.is_unique and np.isin(tid, z['train_id']).all():
            k = idx.get_indexer(tid)
            return dict(E_nominal=z['E_nominal'][k], gmd=z['gmd'][k], mbar=z['mbar'][k])
    out = dict(E_nominal=np.round(HC / per_train(run, 'undulator_wavelength', tid), 2),
               gmd=per_train(run, 'gmd_hall_fast', tid), mbar=per_train(run, 'mbar_target', tid))
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f'{f.stem}.tmp{os.getpid()}.npz')
    np.savez(tmp, train_id=tid, **out); os.replace(tmp, f)
    return out


def _undulator_E(run, tid):
    return train_info(run, tid)['E_nominal']


def _per_train_coords(run, tid, recompute=False):
    t = train_info(run, tid, recompute)
    return dict(E_nominal=('train_id', t['E_nominal']), E_real=('train_id', nominal_to_real(t['E_nominal'])),
                gmd=('train_id', t['gmd']), mbar=('train_id', t['mbar']))


def _saturated(raw, setup, regions):
    """Lazy bool per train: any raw pixel >= SAT_FRAC x sat_raw in the raw windows of the regions."""
    flags = []
    for roi in [region_roi(setup, r) for r in regions]:
        w = marana.raw_window(roi, setup['angle'], (raw.sizes[D1], raw.sizes[D2]))
        flags.append(raw.isel(**w).max((D1, D2)) >= SAT_FRAC * setup.get('sat_raw', SAT_RAW))
    return xr.concat(flags, 'roi').any('roi')


def _day(run):
    try:
        import runtable
        rt = runtable.load()
        return str(rt.loc[int(run), 'logbook_day']) if int(run) in rt.index else None
    except Exception:                                                  # noqa
        return None


# ============================================================================================== scan bookkeeping
def steps(E):
    """Scan bookkeeping per shot: position within the visit of a step, pass number, direction (+1 up, -1 down)."""
    E = np.nan_to_num(np.asarray(E, float), nan=-1.0)
    change = np.r_[True, E[1:] != E[:-1]]
    visit = np.cumsum(change) - 1
    first = np.where(change)[0]
    pos = np.arange(len(E)) - first[visit]
    Ev = E[first]
    if len(Ev) < 2:
        return pos, np.zeros(len(E), int), np.ones(len(E))
    d = np.sign(np.diff(Ev)).astype(float)
    d[d == 0] = np.nan
    d = pd.Series(np.r_[d[:1], d]).bfill().ffill().fillna(1).values      # direction of each visit
    pas = np.cumsum(np.r_[False, d[1:] != d[:-1]])
    return pos, pas[visit], d[visit]


# ============================================================================================== 1) run sums (cache)
def _sum_block(block, labels, bg, M, offset, out_shape, thr):
    """Worker: one chunk of raw windows (train, h, w) -> {group: sum of the rotated ROI}, shots per group,
    saturated shots per group (counted only: saturated shots are summed like all others)."""
    from scipy import ndimage                       # self-contained: workers cannot import packages/
    blk = np.asarray(block)
    sat = blk.reshape(blk.shape[0], -1).max(1) >= thr
    use = labels >= 0                               # every shot after SKIP; saturated ones are NOT dropped
    sums, n, nsat = {}, {}, {}
    for g in np.unique(labels[labels >= 0]):
        nsat[int(g)] = int(((labels == g) & sat).sum())
        m = use & (labels == g)
        if m.any():
            acc = np.zeros(out_shape, 'float64')
            out = np.empty(out_shape, 'float32')
            for a in blk[m]:                        # bilinear, as marana.rotated_roi
                ndimage.affine_transform(a.astype('float32') - bg, M, offset=offset, output_shape=out_shape, order=1,
                                         mode='constant', cval=np.nan, output=out, prefilter=False)
                acc += np.nan_to_num(out)
            sums[int(g)] = acc
            n[int(g)] = int(m.sum())
    return sums, n, nsat


def _sums_dir(run, setup, skip):
    import paths
    r = setup['roi']
    tag = (f'{int(run)}_d1-{r[D1].start}-{r[D1].stop}_d2-{r[D2].start}-{r[D2].stop}_a{setup["angle"]:.4f}'
           f'_dark{setup["dark"]}_skip{skip}_sat{setup.get("sat_raw", SAT_RAW)}_kept')   # _kept: saturated shots summed
                                                                    # (older folders without it dropped them)
    return paths.DB / 'run_sums' / tag


_RECOMPUTED = globals().get('_RECOMPUTED', set())   # (run, cache dir) computed anew this session; survives reload


def run_sums(run, setup, skip=SKIP, cache=True, recompute=False, verbose=True):
    """Sums over the shots of the rotated, dark-subtracted ROI of ``run``, row resolved, one per group =
    (undulator step, pass) (single-energy run: one group). The first ``skip`` shots after each undulator change
    are left out; saturated shots (any raw pixel of the ROI window >= SAT_FRAC x sat_raw) are summed and counted.
    One pass over the frames on the dask cluster, cached in db/run_sums/ (key: run, ROI, angle, dark, skip, sat).
    Returns Dataset: sum (group, marana_dim_1, marana_dim_2) float32 [memory-mapped]; per group E_nominal,
    E_real, pass, direction, n_shots, n_saturated, mbar.
    recompute=True: compute anew and overwrite the cache, once per run and session (later calls read it)."""
    d = _sums_dir(run, setup, skip)
    force = recompute and (int(run), str(d)) not in _RECOMPUTED
    if force or not (cache and (d / 'meta.json').exists()):
        _compute_sums(run, setup, skip, d, verbose)
        _RECOMPUTED.add((int(run), str(d)))
    meta = json.loads((d / 'meta.json').read_text())
    S = np.load(d / 'sums.npy', mmap_mode='r')
    g = pd.DataFrame(meta['groups'])
    ds = xr.Dataset({'sum': (('group', D1, D2), S)},
                    coords={'group': np.arange(len(g)), D1: np.arange(*meta['d1']), D2: np.arange(*meta['d2']),
                            **{c: ('group', g[c].values) for c in g.columns}})
    ds.attrs.update(run=int(run), n_trains=meta['n_trains'], mbar=meta['mbar'], day=meta.get('day'),
                    is_scan=meta['is_scan'], skip=skip)
    return ds


def _compute_sums(run, setup, skip, d, verbose):
    import dask
    import cloudpickle
    t0 = time.time()
    raw = _fab().marana.load(daq_run=int(run))
    n1, n2 = raw.sizes[D1], raw.sizes[D2]
    roi = setup['roi']
    win = marana.raw_window(roi, setup['angle'], (n1, n2))
    (y0, y1), (x0, x1) = roi[D1].indices(n1)[:2], roi[D2].indices(n2)[:2]
    M = marana._rot_matrix(setup['angle'])
    c = np.array([(n1 - 1) / 2, (n2 - 1) / 2])
    offset = M @ (np.array([y0, x0]) - c) + c - np.array([win[D1].start, win[D2].start])
    out_shape = (y1 - y0, x1 - x0)
    bg = np.asarray(marana.mean_frame(setup['dark']), 'float32')[win[D1], win[D2]]

    sub = raw.isel(**win).transpose('train_id', D1, D2)
    tid = sub.train_id.values
    info = train_info(run, tid, recompute=True)                       # a recompute of the sums renews these too
    E = info['E_nominal']
    pos, pas, direc = steps(E)
    is_scan = bool(np.unique(E[np.isfinite(E)]).size > 1)
    key = pd.DataFrame({'E': np.nan_to_num(E, nan=-1.0), 'pass': pas if is_scan else 0,
                        'dir': direc if is_scan else 0})
    groups = key[pos >= skip].drop_duplicates().sort_values(['E', 'pass']).reset_index(drop=True)
    gid = {tuple(r): i for i, r in enumerate(groups.itertuples(index=False))}
    labels = np.array([gid.get(tuple(r), -1) if p >= skip else -1
                       for r, p in zip(key.itertuples(index=False), pos)], int)
    mbar = info['mbar']

    cloudpickle.register_pickle_by_value(sys.modules[__name__])        # workers cannot import packages/
    data = sub.data.rechunk({1: -1, 2: -1})
    blocks = data.to_delayed().ravel()
    edges = np.r_[0, np.cumsum(data.chunks[0])]
    bgd = dask.delayed(bg, pure=True)
    thr = SAT_FRAC * setup.get('sat_raw', SAT_RAW)
    tasks = [dask.delayed(_sum_block)(b, labels[edges[i]:edges[i + 1]], bgd, M, offset, out_shape, thr)
             for i, b in enumerate(blocks)]
    G = len(groups)
    acc = np.zeros((G, *out_shape), 'float64')
    n = np.zeros(G, int); nsat = np.zeros(G, int)

    def _add(res):
        s_, n_, ns_ = res
        for g, v in s_.items():
            acc[g] += v
        for g, v in n_.items():
            n[g] += v
        for g, v in ns_.items():
            nsat[g] += v
    if verbose:
        print(f'run {run}: one pass over {len(tid)} shots, {G} groups ({len(tasks)} chunks; first time, then cached)',
              flush=True)
    try:
        from dask.distributed import default_client, as_completed
        client = default_client()
        futs = client.compute(tasks)
        for k, (f, res) in enumerate(as_completed(futs, with_results=True)):
            _add(res); f.release()
            if verbose and (k + 1) % max(1, len(tasks) // 5) == 0:
                print(f'   {k + 1}/{len(tasks)} chunks  [{time.time() - t0:.0f} s]', flush=True)
    except (ImportError, ValueError):
        for res in dask.compute(*tasks):
            _add(res)

    mb = []
    for i in range(G):
        m = labels == i
        mb.append(float(np.nanmedian(mbar[m])) if m.any() and np.isfinite(mbar[m]).any() else np.nan)
    E_nom = groups['E'].replace(-1.0, np.nan).values
    meta = dict(run=int(run), n_trains=int(len(tid)), is_scan=is_scan, d1=[y0, y1], d2=[x0, x1],
                mbar=float(np.nanmedian(mbar)) if np.isfinite(mbar).any() else None, day=_day(run),
                setup=dict(angle=setup['angle'], dark=setup['dark'], roi={k: [v.start, v.stop] for k, v in roi.items()}),
                groups=dict(E_nominal=list(map(float, E_nom)), E_real=list(map(float, nominal_to_real(E_nom))),
                            **{'pass': groups['pass'].astype(int).tolist(),
                               'direction': groups['dir'].astype(int).tolist()},
                            n_shots=n.tolist(), n_saturated=nsat.tolist(), mbar=mb))
    import os
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f'sums.tmp{os.getpid()}.npy'                    # new file + rename: a memory-mapped old one stays valid
    np.save(tmp, acc.astype('float32')); os.replace(tmp, d / 'sums.npy')
    tmp = d / f'meta.tmp{os.getpid()}.json'
    tmp.write_text(json.dumps(meta, indent=1)); os.replace(tmp, d / 'meta.json')
    if verbose:
        print(f'run {run}: {int(n.sum())} shots summed, {int(nsat.sum())} of them saturated (kept)  '
              f'[{time.time() - t0:.0f} s] -> {d.name}', flush=True)


def region_sum(sums, rows):
    """Sum over the rows ``rows`` (slice along marana_dim_1) -> (group, marana_dim_2), float64."""
    sel = sums['sum'].sel({D1: slice(rows.start, rows.stop - 1)})
    return xr.DataArray(np.asarray(sel.values, 'float64').sum(1), dims=('group', D2),
                        coords={'group': sums.group, D2: sums[D2], **{c: sums[c] for c in sums['sum'].coords
                                                                       if sums[c].dims == ('group',)}})


# ============================================================================================== 1b) sums per intensity bin
I_EDGES = 10.0 ** np.arange(2, 9.01, 0.25)          # per-shot reference intensity bins (counts), 4 per decade


def _sum_block_ibin(block, blk_id, bg, M, offset, out_shape, thr, rrows, edges):
    """Worker: one chunk of raw windows -> {(block, intensity bin): sum of the rotated ROI}, shots per key, and per
    shot the reference intensity (sum over the rows ``rrows`` of the rotated ROI; NaN: left out by SKIP).
    Saturated shots are summed like all others and only flagged."""
    from scipy import ndimage                       # self-contained: workers cannot import packages/
    blk = np.asarray(block)
    sat = blk.reshape(blk.shape[0], -1).max(1) >= thr
    I = np.full(len(blk), np.nan)
    sums, n = {}, {}
    out = np.empty(out_shape, 'float32')
    for i in np.where(blk_id >= 0)[0]:              # saturated shots are NOT dropped
        ndimage.affine_transform(blk[i].astype('float32') - bg, M, offset=offset, output_shape=out_shape, order=1,
                                 mode='constant', cval=np.nan, output=out, prefilter=False)
        f = np.nan_to_num(out)
        I[i] = float(f[rrows[0]:rrows[1]].sum())
        key = (int(blk_id[i]), int(np.searchsorted(edges, I[i])))
        if key not in sums:
            sums[key] = np.zeros(out_shape, 'float64'); n[key] = 0
        sums[key] += f; n[key] += 1
    return sums, n, I, sat


def intensity_sums(run, setup, n_blocks=4, skip=SKIP, edges=None, recompute=False, verbose=True, n_trains=None):
    """Like run_sums for a single-energy run, but split by the per-shot intensity of the reference region (sum over
    its rows of the rotated, dark-subtracted ROI: the light that reaches the spectrometer in this window, not
    changed by the gas) in fixed log bins ``edges`` (default I_EDGES, 4 per decade), and by shot block (n_blocks
    equal parts of the run, for error bars). The first ``skip`` shots are left out; saturated shots are kept and
    flagged (per shot `saturated`).
    One pass over the frames, cached in db/run_sums_ibin/ (key: run, ROI, angle, dark, reference rows, blocks).
    n_trains: only the first n_trains shots (quick look; own cache folder, suffix _n<N>).
    Returns Dataset: sum (group, marana_dim_1, marana_dim_2) float32 [memory-mapped], per group block, ibin,
    I_lo, I_hi, n_shots; per shot (dim shot): train_id, I_ref (NaN: not used), gmd, saturated."""
    import os
    edges = I_EDGES if edges is None else np.asarray(edges, float)
    rr = setup['regions']['reference']
    d = _sums_dir(run, setup, skip)
    d = d.parent.parent / 'run_sums_ibin' / f'{d.name}_ref{rr.start}-{rr.stop}_b{n_blocks}_e{len(edges)}-{edges[0]:g}-{edges[-1]:g}'
    if n_trains:
        d = d.with_name(f'{d.name}_n{int(n_trains)}')
    if recompute or not (d / 'meta.json').exists():
        _compute_ibin(run, setup, n_blocks, skip, edges, d, verbose, n_trains)
    meta = json.loads((d / 'meta.json').read_text())
    S = np.load(d / 'sums.npy', mmap_mode='r')
    z = np.load(d / 'shots.npz')
    g = pd.DataFrame(meta['groups'])
    ds = xr.Dataset({'sum': (('group', D1, D2), S),
                     'I_ref': ('shot', z['I_ref']), 'gmd': ('shot', z['gmd']), 'saturated': ('shot', z['saturated'])},
                    coords={'group': np.arange(len(g)), D1: np.arange(*meta['d1']), D2: np.arange(*meta['d2']),
                            'train_id': ('shot', z['train_id']),
                            **{c: ('group', g[c].values) for c in g.columns}})
    ds.attrs.update(run=int(run), mbar=meta['mbar'], n_blocks=n_blocks, ref_rows=(rr.start, rr.stop),
                    n_trains=meta['n_trains'])
    return ds


def _compute_ibin(run, setup, n_blocks, skip, edges, d, verbose, n_trains=None):
    import dask
    import os
    import cloudpickle
    t0 = time.time()
    raw = _fab().marana.load(daq_run=int(run))
    if n_trains:
        raw = raw.isel(train_id=slice(0, int(n_trains)))
    n1, n2 = raw.sizes[D1], raw.sizes[D2]
    roi = setup['roi']
    win = marana.raw_window(roi, setup['angle'], (n1, n2))
    (y0, y1), (x0, x1) = roi[D1].indices(n1)[:2], roi[D2].indices(n2)[:2]
    M = marana._rot_matrix(setup['angle'])
    c = np.array([(n1 - 1) / 2, (n2 - 1) / 2])
    offset = M @ (np.array([y0, x0]) - c) + c - np.array([win[D1].start, win[D2].start])
    out_shape = (y1 - y0, x1 - x0)
    bg = np.asarray(marana.mean_frame(setup['dark']), 'float32')[win[D1], win[D2]]
    rr = setup['regions']['reference']
    rrows = (max(rr.start - y0, 0), min(rr.stop - y0, out_shape[0]))

    sub = raw.isel(**win).transpose('train_id', D1, D2)
    tid = sub.train_id.values
    info = train_info(run, tid)
    E = info['E_nominal']
    if np.unique(E[np.isfinite(E)]).size > 1:
        print(f'run {run} is an undulator scan: all steps pooled, binned by intensity only')
    pos, _, _ = steps(E)
    N = len(tid)
    blk_id = np.minimum(np.arange(N) * n_blocks // N, n_blocks - 1)
    blk_id[pos < skip] = -1

    cloudpickle.register_pickle_by_value(sys.modules[__name__])        # workers cannot import packages/
    data = sub.data.rechunk({1: -1, 2: -1})
    blocks = data.to_delayed().ravel()
    ce = np.r_[0, np.cumsum(data.chunks[0])]
    bgd = dask.delayed(bg, pure=True)
    thr = SAT_FRAC * setup.get('sat_raw', SAT_RAW)
    tasks = [dask.delayed(_sum_block_ibin)(b, blk_id[ce[i]:ce[i + 1]], bgd, M, offset, out_shape, thr, rrows, edges)
             for i, b in enumerate(blocks)]
    acc, cnt = {}, {}
    I = np.full(N, np.nan); sat = np.zeros(N, bool)

    def _add(i, res):
        s_, n_, I_, sat_ = res
        for k, v in s_.items():
            if k in acc:
                acc[k] += v; cnt[k] += n_[k]
            else:
                acc[k] = v; cnt[k] = n_[k]
        I[ce[i]:ce[i + 1]] = I_; sat[ce[i]:ce[i + 1]] = sat_
    if verbose:
        print(f'run {run}: one pass over {N} shots, binned by reference intensity ({len(tasks)} chunks; '
              f'first time, then cached)', flush=True)
    try:
        from dask.distributed import default_client, as_completed
        client = default_client()
        futs = client.compute(tasks)
        index = {f.key: i for i, f in enumerate(futs)}
        for k, (f, res) in enumerate(as_completed(futs, with_results=True)):
            _add(index[f.key], res); f.release()
            if verbose and (k + 1) % max(1, len(tasks) // 5) == 0:
                print(f'   {k + 1}/{len(tasks)} chunks  [{time.time() - t0:.0f} s]', flush=True)
    except (ImportError, ValueError):
        for i, res in enumerate(dask.compute(*tasks)):
            _add(i, res)

    keys = sorted(acc)
    ext = np.r_[0.0, edges, np.inf]
    groups = dict(block=[k[0] for k in keys], ibin=[k[1] for k in keys],
                  I_lo=[float(ext[k[1]]) for k in keys], I_hi=[float(ext[k[1] + 1]) for k in keys],
                  n_shots=[int(cnt[k]) for k in keys])
    mbar = info['mbar']
    meta = dict(run=int(run), n_trains=int(N), d1=[y0, y1], d2=[x0, x1], ref_rows=[rr.start, rr.stop],
                n_blocks=int(n_blocks), edges=list(map(float, edges)),
                mbar=float(np.nanmedian(mbar)) if np.isfinite(mbar).any() else None,
                setup=dict(angle=setup['angle'], dark=setup['dark'], roi={k: [v.start, v.stop] for k, v in roi.items()}),
                groups=groups)
    d.mkdir(parents=True, exist_ok=True)
    S = np.stack([acc[k] for k in keys]).astype('float32') if keys else np.zeros((0, *out_shape), 'float32')
    tmp = d / f'sums.tmp{os.getpid()}.npy'
    np.save(tmp, S); os.replace(tmp, d / 'sums.npy')
    tmp = d / f'shots.tmp{os.getpid()}.npz'
    np.savez(tmp, train_id=tid, I_ref=I, gmd=info['gmd'], saturated=sat); os.replace(tmp, d / 'shots.npz')
    tmp = d / f'meta.tmp{os.getpid()}.json'
    tmp.write_text(json.dumps(meta, indent=1)); os.replace(tmp, d / 'meta.json')
    if verbose:
        print(f'run {run}: {int(sum(cnt.values()))} shots in {len(keys)} (block, intensity) groups, '
              f'{int(sat.sum())} of them saturated (kept)  [{time.time() - t0:.0f} s] -> {d.name}', flush=True)


def select_sums(ds, I_range=None, blocks=None):
    """Sum of the groups of an intensity_sums Dataset whose intensity bin lies inside I_range = (lo, hi) (counts;
    None: all) and whose block is in ``blocks`` (None: all) -> (marana_dim_1, marana_dim_2) float64, shots used."""
    g = np.ones(ds.sizes['group'], bool)
    if I_range is not None:
        g &= (ds.I_lo.values >= I_range[0] * (1 - 1e-9)) & (ds.I_hi.values <= I_range[1] * (1 + 1e-9))
    if blocks is not None:
        g &= np.isin(ds.block.values, list(blocks))
    S = np.asarray(ds['sum'].values[g], 'float64').sum(0) if g.any() else np.zeros(ds['sum'].shape[1:])
    return xr.DataArray(S, dims=(D1, D2), coords={D1: ds[D1], D2: ds[D2]}), int(ds.n_shots.values[g].sum())


def bin_window(I_range, edges=None):
    """Snap (lo, hi) to the bin edges it contains (what select_sums uses)."""
    edges = I_EDGES if edges is None else np.asarray(edges, float)
    ext = np.r_[0.0, edges, np.inf]
    lo = ext[np.searchsorted(ext, I_range[0] * (1 - 1e-9))]
    hi = ext[np.searchsorted(ext, I_range[1] * (1 + 1e-9), side='right') - 1]
    return float(lo), float(hi)


# ============================================================================================== 2) undulator scans
def centroid(spec, frac=0.3):
    """Centroid pixel of spectra (..., marana_dim_2) over the part above frac x max (robust against the offset)."""
    px = spec[D2].values.astype(float)
    S = np.nan_to_num(np.asarray(spec.values, float))
    w = np.clip(S - frac * S.max(-1, keepdims=True), 0, None)
    return (w * px).sum(-1) / np.maximum(w.sum(-1), 1e-12)


def undulator_points(runs, setup, region='reference', min_shots=20, recompute=False):
    """Centroid of the mean ``region`` spectrum per (step, pass) of each undulator scan in ``runs``.
    Returns DataFrame run, E_nominal, E_real, lambda_nm, pass, direction, n_shots, centroid_px."""
    out = []
    for run in runs:
        s = run_sums(run, setup, recompute=recompute)
        spec = region_sum(s, setup['regions'][region])
        n = s.n_shots.values
        ok = n >= min_shots
        t = pd.DataFrame(dict(run=int(run), E_nominal=s.E_nominal.values, E_real=s.E_real.values,
                              **{'pass': s['pass'].values}, direction=s.direction.values, n_shots=n,
                              centroid_px=centroid(spec)))[ok]
        out.append(t)
    t = pd.concat(out, ignore_index=True)
    t.insert(3, 'lambda_nm', HC / t.E_real)
    t.attrs = dict(runs=[int(r) for r in runs], region=region)
    return t


def fit_slope(points, clip=4.0):
    """Preview (undulator only): centroid_px = a + b lambda, outliers > clip x robust sigma dropped. Returns dict
    k_nm_per_px, lambda0_und_nm (wavelength at PX0 by the undulator formula), rms_px, n_points, n_dropped; adds
    columns resid_px, used to ``points``."""
    x, y = points.lambda_nm.values, points.centroid_px.values
    use = np.isfinite(x) & np.isfinite(y)
    for _ in range(10):
        b, a = np.polyfit(x[use], y[use], 1)
        r = y - (a + b * x)
        s = 1.4826 * np.median(np.abs(r[use] - np.median(r[use])))
        new = np.isfinite(r) & (np.abs(r) <= clip * max(s, 0.1))
        if (new == use).all():
            break
        use = new
    points['resid_px'], points['used'] = r, use
    return dict(runs=points.attrs.get('runs'), region=points.attrs.get('region'), k_nm_per_px=float(1 / b),
                lambda0_und_nm=float((PX0 - a) / b), rms_px=float(np.std(r[use])), n_points=int(use.sum()),
                n_dropped=int((~use).sum()))


def slope_cal(slope):
    """Calibration from the undulator alone (formula as offset)."""
    return _cal(slope['k_nm_per_px'], slope['lambda0_und_nm'])


def step_maps(runs, setup, region='reference', recompute=False):
    """Mean ``region`` spectrum per undulator position (passes together) of each scan: {run: DataArray
    (E_real, marana_dim_2)}."""
    out = {}
    for run in runs:
        s = run_sums(run, setup, recompute=recompute)
        spec = region_sum(s, setup['regions'][region])
        df = pd.DataFrame({'E': s.E_real.values, 'g': np.arange(s.sizes['group'])})
        rows, Es = [], []
        for e, g in df.groupby('E'):
            n = s.n_shots.values[g.g.values].sum()
            if n:
                rows.append(spec.values[g.g.values].sum(0) / n); Es.append(e)
        out[int(run)] = xr.DataArray(np.array(rows), dims=('E_real', D2), coords={'E_real': Es, D2: spec[D2].values})
    return out


def plot_step1(points, slope, maps, norm=True):
    """One map per scan (mean spectrum per undulator position, each row / its max if ``norm``; centroids + fit)
    and the fit of all centroids vs real undulator energy (up / down passes, dropped points)."""
    import matplotlib.pyplot as plt
    nm = len(maps)
    fig, ax = plt.subplots(1, nm + 1, figsize=(6.5 * (nm + 1), 5), layout='constrained', squeeze=False)
    ax = ax[0]
    cal_u = slope_cal(slope)
    e = np.linspace(points.E_real.min(), points.E_real.max(), 100)
    for a, (run, m) in zip(ax[:-1], maps.items()):
        S = m.values / (np.nanmax(m.values, 1, keepdims=True) if norm else 1)
        Er, px = m.E_real.values, m[D2].values
        dE = np.median(np.diff(Er)) if len(Er) > 1 else 0.01
        im = a.imshow(S, origin='lower', aspect='auto', interpolation='nearest',
                      extent=[px[0] - 0.5, px[-1] + 0.5, Er[0] - dE / 2, Er[-1] + dE / 2])
        cen = points[(points.run == run) & points.used].groupby('E_real').centroid_px.mean()
        a.plot(cen.values, cen.index, 'w.', ms=3, label='centroid (mean over passes)')
        a.plot(pixel(cal_u, e), e, 'r-', lw=1, label='fit (all scans)')
        a.set(xlim=(px[0], px[-1]), xlabel=f'{D2} (px)', ylabel='real undulator energy (eV)',
              title=f'{run}: {slope["region"]} region, mean per position')
        a.legend(fontsize=8, loc='upper left')
        fig.colorbar(im, ax=a, label='/ row max' if norm else 'counts')
    a = ax[-1]
    for run in points.run.unique():
        for dd, mk in [(1, '.'), (-1, 'x')]:
            g = points[(points.run == run) & (points.direction == dd) & points.used]
            if len(g):
                a.plot(g.E_real, g.centroid_px, mk, ms=4,
                       label=f'{run} {"up" if dd == 1 else "down"} ({len(g)}, mean resid {g.resid_px.mean():+.2f} px)')
    bad = points[~points.used]
    a.plot(bad.E_real, bad.centroid_px, 'k+', ms=8, label=f'dropped ({len(bad)})')
    em = float(points.E_real.mean())
    a.plot(e, pixel(cal_u, e), 'k-', lw=1,
           label=f'fit: {1e3 * abs(dispersion(cal_u, float(pixel(cal_u, em)))):.3f} meV/px at {em:.2f} eV, '
                 f'rms {slope["rms_px"]:.2f} px')
    a.set(xlabel='real undulator energy (eV, logbook formula)', ylabel=f'centroid of the {slope["region"]} region (px)',
          title='Step 1: undulator scans -> dispersion (preview, undulator only)')
    a.legend(fontsize=7)
    return fig


# ============================================================================================== 3) lines
def _ratio(s, regions):
    S = region_sum(s, regions['signal']); R = region_sum(s, regions['reference'])
    return S, R


def od_runs(line_runs, setup, frac=LIT_FRAC, recompute=False):
    """line_runs: list of (run, 0 mbar run or None). Per run: pooled OD over all its steps
    -ln([sum S / sum R] / [sum S0 / sum R0]) where lit, and the OD per undulator position (passes together) for the
    map. Without a 0 mbar run: -ln(S / R) minus its median. Returns {run: dict(od, od_map, ref0, mbar, lit)}."""
    out = {}
    for run, ref0 in line_runs:
        s = run_sums(run, setup, recompute=recompute)
        S, R = _ratio(s, setup['regions'])
        Sp, Rp = S.sum('group'), R.sum('group')
        nrow = {k: setup['regions'][k].stop - setup['regions'][k].start for k in ('signal', 'reference')}
        per = lambda x, n, k: x / max(int(n), 1) / nrow[k]                 # counts per shot and row
        spec = dict(signal=per(Sp, s.n_shots.sum(), 'signal'), reference=per(Rp, s.n_shots.sum(), 'reference'))
        lit = (Rp > frac * Rp.max()) & (Sp > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            if ref0 is not None:
                s0 = run_sums(ref0, setup, recompute=recompute)
                S0, R0 = _ratio(s0, setup['regions'])
                S0p, R0p = S0.sum('group'), R0.sum('group')
                spec.update(signal0=per(S0p, s0.n_shots.sum(), 'signal'),
                            reference0=per(R0p, s0.n_shots.sum(), 'reference'))
                lit &= (R0p > frac * R0p.max()) & (S0p > 0)
                A = S0p / R0p
            else:
                A = xr.ones_like(Rp)
            od = (-np.log(Sp / Rp / A)).where(lit)
            off = float(od.median()) if ref0 is None else 0.0        # no 0 mbar run: only the shape counts
            od = od - off
            # map: passes together, rows sorted by energy
            df = pd.DataFrame({'E': s.E_real.values, 'g': np.arange(s.sizes['group'])})
            rows, Es = [], []
            for e, g in df.groupby('E', dropna=False):
                Sg, Rg = S.values[g.g.values].sum(0), R.values[g.g.values].sum(0)
                m = (Rg > frac * Rg.max()) & (Sg > 0) & lit.values
                rows.append(np.where(m, -np.log(Sg / Rg / A.values), np.nan) - off); Es.append(e)
        out[int(run)] = dict(od=od, spec=spec, lit=lit, od_map=xr.DataArray(np.array(rows), dims=('E_real', D2),
                                                        coords={'E_real': Es, D2: S[D2].values}),
                             ref0=ref0, mbar=s.attrs['mbar'], n_shots=int(s.n_shots.sum()),
                             n_saturated=int(s.n_saturated.sum()), is_scan=s.attrs['is_scan'], day=s.attrs['day'])
    return out


def predicted_lines(cal, px_range):
    """He lines whose pixel (by ``cal``) lies in px_range -> {line: px}."""
    out = {}
    for k, e in HE_LINES.items():
        p = float(pixel(cal, e))
        if px_range[0] <= p <= px_range[1]:
            out[k] = p
    return out


def plot_lines(ods, cal, lines=None, found=None, fits=None):
    """One row per line run: signal (run, and its 0 mbar run dashed), reference (the same), OD with the line fits.
    Mean counts per shot and row; grey = not lit (left out of the OD). Dotted: where ``cal`` (undulator calibration)
    puts the He lines; red: your assignment ``lines``; fits from fit_line_positions (``found``, ``fits``)."""
    import matplotlib.pyplot as plt
    n = len(ods)
    fig, ax = plt.subplots(n, 3, figsize=(19, 3.3 * n + 0.6), layout='constrained', squeeze=False,
                           width_ratios=[1, 1, 1.4])
    sec = lambda a: a.secondary_xaxis('top', functions=(lambda p: energy(cal, p), lambda e: pixel(cal, e)))
    for row, (run, d) in zip(ax, ods.items()):
        px = d['od'][D2].values
        lit = d['lit'].values
        lo, hi = (px[lit].min(), px[lit].max()) if lit.any() else (px[0], px[-1])
        for a, k in zip(row[:2], ('signal', 'reference')):
            a.plot(px, d['spec'][k].values, color='tab:orange' if k == 'signal' else 'tab:cyan', lw=1.2,
                   label=f'{run} ({d["n_shots"]} shots)')
            if f'{k}0' in d['spec']:
                a.plot(px, d['spec'][f'{k}0'].values, color='k', ls='--', lw=1, label=f'0 mbar {d["ref0"]}')
            a.axvspan(px[0], lo, color='grey', alpha=0.15); a.axvspan(hi, px[-1], color='grey', alpha=0.15)
            a.set(ylabel='counts / shot / row', title=f'{k}' + (f'  -  run {run}' if k == 'signal' else ''))
            a.legend(fontsize=8)
        a = row[2]
        a.plot(px, d['od'].values, 'k-', lw=1, label='OD = -ln T' + ('' if d['ref0'] is not None else
                                                                     ' (no 0 mbar run: shape only)'))
        for k, p in predicted_lines(cal, (lo - 30, hi + 30)).items():
            a.axvline(p, color='grey', ls=':', lw=1)
            a.text(p, 0.98, k, transform=a.get_xaxis_transform(), rotation=90, va='top', ha='right', fontsize=8,
                   color='grey')
        for k, p in (lines or {}).items():
            if p is not None and lo - 30 <= p <= hi + 30:
                a.axvline(p, color='r', lw=0.8, alpha=0.6)
        if found is not None and len(found):
            for r in found[found.run == run].itertuples():
                fs = (fits or {}).get((run, r.line), [])
                for f in fs:
                    a.plot(f['x_fine'], f['y_fine'], color='r' if r.use else 'tab:purple', lw=1, alpha=0.8)
                a.axvline(r.px, color='r' if r.use else 'tab:purple', lw=1.2,
                          label=f'{r.line}: {r.px:.2f} +- {r.err_px:.2f} px' + ('' if r.use else ' (not used)'))
        a.set(xlim=(lo - 30, hi + 30), ylabel='OD',
              title=f'OD: {d["mbar"] or float("nan"):.0f} mbar, 0 mbar run {d["ref0"]}, {d["n_saturated"]} saturated '
                    f'shots (kept)' + (' (scan, all steps)' if d['is_scan'] else ''))
        a.legend(fontsize=8)
        for a in row:
            a.set_xlabel(f'{D2} (px)')
            sec(a).set_xlabel('eV (undulator cal.)' if a is row[0] else '')
    fig.suptitle('line runs: signal, reference and OD (grey: not lit, not used)', fontsize=12)
    return fig


def _lorentz_fit(od, px_guess, half, w_max=15.0):
    from scipy.optimize import curve_fit
    x = od[D2].values.astype(float); y = od.values.astype(float)
    m = (np.abs(x - px_guess) <= half) & np.isfinite(y)
    xs, ys = x[m], y[m]
    if len(xs) < max(8, half):
        raise ValueError(f'only {len(xs)} lit points within +-{half} px of {px_guess:.1f}')
    f = lambda x_, x0, w, A, b0, b1: A / (1 + ((x_ - x0) / w) ** 2) + b0 + b1 * (x_ - px_guess)
    base = float(np.median(np.r_[ys[:4], ys[-4:]]))
    k = int(np.argmax(ys - base))
    p, c = curve_fit(f, xs, ys, p0=[xs[k], 4.0, ys[k] - base, base, 0.0],
                     bounds=([xs.min(), 0.5, -np.inf, -np.inf, -np.inf], [xs.max(), w_max, np.inf, np.inf, np.inf]))
    xf = np.linspace(xs.min(), xs.max(), 400)
    return dict(x0=float(p[0]), x0_err=float(np.sqrt(c[0, 0])), fwhm_px=float(2 * p[1]), A=float(p[2]),
                at_bound=bool(p[1] >= 0.99 * w_max), x_fine=xf, y_fine=f(xf, *p))


def fit_line_positions(ods, lines, cal, half=25, fit=None):
    """Fit every line of ``lines`` {line: px guess or None (= where ``cal`` puts it)} in every run where it is lit:
    Lorentzian + linear baseline in the pooled OD, windows +- (half-5, half, half+5) px; px = median,
    err = half range + fit error. Returns DataFrame run, line, E_eV, guess, px, err_px, fwhm_px, amp, at_bound,
    mbar, ref0, and the fits {(run, line): [fits]}.
    fit(od, px_guess, half) -> dict(x0, x0_err, fwhm_px, A, at_bound, x_fine, y_fine); None: Lorentzian + linear
    baseline (_lorentz_fit). The notebook passes its own (cell "Lines")."""
    fit = _lorentz_fit if fit is None else fit
    rows, fits = [], {}
    for line, guess in lines.items():
        g = float(pixel(cal, HE_LINES[line])) if guess is None else float(guess)
        for run, d in ods.items():
            try:
                fs = [fit(d['od'], g, h) for h in (half - 5, half, half + 5)]
            except Exception:                                          # noqa: not lit there / no fit
                continue
            x0 = np.array([f['x0'] for f in fs])
            rows.append(dict(run=run, line=line, E_eV=HE_LINES[line], guess=g, px=float(np.median(x0)),
                             err_px=float(np.ptp(x0) / 2 + np.median([f['x0_err'] for f in fs])),
                             fwhm_px=float(np.median([f['fwhm_px'] for f in fs])),
                             amp=float(np.median([f['A'] for f in fs])), at_bound=any(f['at_bound'] for f in fs),
                             mbar=d['mbar'], ref0=d['ref0']))
            fits[(run, line)] = fs
    t = pd.DataFrame(rows)
    if len(t):
        t['use'] = (~t.at_bound) & (t.amp > 0)
    return t, fits


def plot_line_fits(ods, found, fits, cal, zoom=60):
    """One panel per fitted (run, line): OD around the line, the three fits, the result."""
    import matplotlib.pyplot as plt
    n = len(found)
    if n == 0:
        print('no line fitted'); return None
    nc = min(4, n)
    fig, ax = plt.subplots(int(np.ceil(n / nc)), nc, figsize=(4.5 * nc, 3.6 * np.ceil(n / nc)), layout='constrained',
                           squeeze=False)
    for a, r in zip(ax.ravel(), found.itertuples()):
        od = ods[r.run]['od']
        m = np.abs(od[D2].values - r.px) <= zoom
        a.plot(od[D2].values[m], od.values[m], 'k.', ms=3)
        for f in fits[(r.run, r.line)]:
            a.plot(f['x_fine'], f['y_fine'], lw=1)
        a.axvline(r.px, color='r', lw=1); a.axvline(r.guess, color='grey', ls=':', lw=1)
        a.set(title=f'{r.run} {r.line}: {r.px:.2f} +- {r.err_px:.2f} px' + (' (width at bound)' if r.at_bound else ''),
              xlabel=f'{D2} (px)', ylabel='OD')
        a.title.set_fontsize(9)
    for a in ax.ravel()[n:]:
        a.axis('off')
    return fig


# ============================================================================================== 4) joint fit
def fit_joint(points, found, und_sigma=None, line_floor=0.3):
    """One fit of k, lambda0 and the undulator offset dE (true energy = formula + dE) to
    - the undulator centroids (points with used=True): px = PX0 + (HC / (E_real + dE) - lambda0) / k, sigma und_sigma
      (None: rms of the preview fit),
    - the line positions (found with use=True): px = PX0 + (HC / E_line - lambda0) / k, sigma max(err_px, line_floor).
    Without lines dE is fixed to 0 (undulator formula). Returns the calibration dict and the residual tables."""
    from scipy.optimize import least_squares
    P = points[points.get('used', True)]
    L = found[found.use] if len(found) else found
    su = float(und_sigma if und_sigma is not None else np.std(P.resid_px) if 'resid_px' in P else 4.0)
    sl = np.maximum(L.err_px.values, line_floor) if len(L) else np.array([])
    free_dE = len(L) > 0

    def model(p):
        k, lam0 = p[0], p[1]
        dE = p[2] if free_dE else 0.0
        ru = (P.centroid_px.values - (PX0 + (HC / (P.E_real.values + dE) - lam0) / k)) / su
        rl = (L.px.values - (PX0 + (HC / L.E_eV.values - lam0) / k)) / sl if len(L) else np.array([])
        return np.r_[ru, rl]
    b, a = np.polyfit(P.lambda_nm, P.centroid_px, 1)
    p0 = [1 / b, (PX0 - a) / b] + ([0.0] if free_dE else [])
    res = least_squares(model, p0, x_scale=[1e-4, 1e-2] + ([1e-2] if free_dE else []))
    J = res.jac
    cov = np.linalg.pinv(J.T @ J) * max(1.0, float(np.sum(res.fun ** 2) / max(1, len(res.fun) - len(p0))))
    err = np.sqrt(np.diag(cov))
    k, lam0 = res.x[:2]
    dE = res.x[2] if free_dE else 0.0
    cal = _cal(k, lam0)
    up = P.assign(E_true=P.E_real + dE)
    up['resid_px'] = up.centroid_px - pixel(cal, up.E_true)
    up['resid_meV'] = 1e3 * (energy(cal, up.centroid_px) - up.E_true)
    lt = found.copy()
    if len(lt):
        lt['cal_px'] = pixel(cal, lt.E_eV)
        lt['resid_px'] = lt.px - lt.cal_px
        lt['resid_meV'] = 1e3 * (energy(cal, lt.px) - lt.E_eV)
    px_ref = float(L.px.mean()) if len(L) else float(P.centroid_px.mean())
    cal.update(k_err=float(err[0]), lambda0_err=float(err[1]),
               undulator_offset_meV=float(1e3 * dE), undulator_offset_err_meV=float(1e3 * err[2]) if free_dE else None,
               dE_per_px_meV=float(1e3 * abs(dispersion(cal, px_ref))), px_ref=px_ref,
               rms_undulator_px=float(np.std(up.resid_px)), n_undulator=int(len(P)), n_lines=int(len(L)),
               chi2_red=float(np.sum(res.fun ** 2) / max(1, len(res.fun) - len(p0))),
               model='lambda = lambda0 + k (px - px0); E = hc / lambda; undulator true = formula + offset')
    return cal, up, lt


def plot_final(cal, up, lt, ods=None):
    """Left: pixel vs photon energy, the calibration, undulator centroids (at formula + offset), lines.
    Middle: residuals (meV). Right: pooled OD of the line runs on the calibrated axis, He lines marked."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3 if ods else 2, figsize=(21 if ods else 14, 5), layout='constrained')
    e = np.linspace(min(up.E_true.min(), lt.E_eV.min() if len(lt) else 99) - 0.05,
                    max(up.E_true.max(), lt.E_eV.max() if len(lt) else 0) + 0.05, 200)
    ax[0].plot(up.E_true, up.centroid_px, '.', ms=3, color='tab:blue', alpha=0.5,
               label=f'undulator centroids ({len(up)}), formula {cal["undulator_offset_meV"]:+.1f} meV')
    ax[0].plot(e, pixel(cal, e), 'k-', lw=1, label=f'calibration: {cal["dE_per_px_meV"]:.3f} meV/px at px '
                                                  f'{cal["px_ref"]:.0f}')
    ax[1].plot(up.E_true, up.resid_meV, '.', ms=3, color='tab:blue', alpha=0.4,
               label=f'undulator, rms {np.std(up.resid_meV):.1f} meV')
    if len(lt):
        for u, mk in [(True, 'o'), (False, 'x')]:
            g = lt[lt.use == u]
            if len(g):
                ax[0].plot(g.E_eV, g.px, mk, color='r', ms=7, label='lines' + ('' if u else ' (not used)'))
                ax[1].errorbar(g.E_eV, g.resid_meV, yerr=g.err_px * cal['dE_per_px_meV'], fmt=mk, color='r', ms=6,
                               label='lines' + ('' if u else ' (not used)'))
        for r in lt.itertuples():
            ax[1].annotate(f'{r.line} {r.run}', (r.E_eV, r.resid_meV), fontsize=7, xytext=(3, 3),
                           textcoords='offset points')
    ax[0].set(xlabel='photon energy (eV)', ylabel=f'{D2} (px)', title='calibration')
    ax[0].legend(fontsize=8)
    ax[1].axhline(0, color='grey', lw=0.5)
    ax[1].set(xlabel='photon energy (eV)', ylabel='measured - calibration (meV)', title='residuals')
    ax[1].legend(fontsize=8)
    if ods:
        for run, d in ods.items():
            od = d['od']
            ax[2].plot(energy(cal, od[D2].values), od.values, lw=1, label=f'{run} ({d["mbar"] or float("nan"):.0f} mbar)')
        E_all = np.concatenate([energy(cal, d['od'][D2].values[np.isfinite(d['od'].values)]) for d in ods.values()])
        for k, v in HE_LINES.items():
            if E_all.size and E_all.min() <= v <= E_all.max():
                ax[2].axvline(v, color='r', ls=':', lw=1)
                ax[2].text(v, 1.0, k, transform=ax[2].get_xaxis_transform(), rotation=90, va='top', ha='right',
                           fontsize=8, color='r')
        if E_all.size:
            ax[2].set_xlim(E_all.min() - 0.02, E_all.max() + 0.02)
        ax[2].set(xlabel='photon energy (eV, calibrated)', ylabel='OD', title='line runs on the calibrated axis')
        ax[2].legend(fontsize=8)
    return fig


# ============================================================================================== 5) settings
def make_settings(name, setup, cal, und_runs=None, und_region=None, line_runs=None, lines=None, found=None,
                  slope=None, note=''):
    """Everything needed to load runs of this configuration with the energy axis, and where it came from."""
    def _sl(d):
        return {k: [v.start, v.stop] for k, v in d.items()}
    days = sorted({str(x) for x in [_day(r) for r in list(und_runs or []) + [r for r, _ in (line_runs or [])]] if x})
    return dict(
        name=name, created=time.strftime('%Y-%m-%d %H:%M'), note=note, days=days,
        setup=dict(angle=setup['angle'], dark=setup['dark'], roi=_sl(setup['roi']), regions=_sl(setup['regions']),
                   sat_raw=setup.get('sat_raw', SAT_RAW), sat_frac=SAT_FRAC, skip=SKIP, lit_frac=LIT_FRAC),
        calibration=cal,
        inputs=dict(undulator_runs=[int(r) for r in (und_runs or [])], undulator_region=und_region,
                    line_runs=[[int(r), None if r0 is None else int(r0)] for r, r0 in (line_runs or [])],
                    lines_assigned={k: v for k, v in (lines or {}).items()},
                    line_fits=[] if found is None or not len(found) else
                    json.loads(found.drop(columns=[c for c in ('E_true',) if c in found]).to_json(orient='records')),
                    undulator_preview=slope))


def _dir():
    import paths
    d = paths.DB / 'energy_cal'
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(settings, overwrite=False):
    """Write the settings to db/energy_cal/<name>.json. An existing file is kept unless overwrite=True."""
    f = _dir() / f'{settings["name"]}.json'
    if f.exists() and not overwrite:
        raise FileExistsError(f'{f.name} exists: choose another NAME or save(settings, overwrite=True)')
    f.write_text(json.dumps(settings, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else
                            (None if o is pd.NA else str(o))))
    return f


def load(name):
    return json.loads((_dir() / f'{name}.json').read_text())


def available():
    """Saved settings that can be loaded with load_run(run, name)."""
    return sorted(p.stem for p in _dir().glob('*.json') if 'calibration' in json.loads(p.read_text()))


def load_setup(name):
    """(setup, calibration) saved under ``name``."""
    st = load(name)
    if 'calibration' not in st:
        raise ValueError(f'{name}.json is an old calibration file without settings: redo the calibration in '
                         f'notebook 01 and save it under a name')
    s = st['setup']
    setup = dict(name=name, angle=s['angle'], dark=s['dark'], roi={k: slice(*v) for k, v in s['roi'].items()},
                 regions={k: slice(*v) for k, v in s['regions'].items()}, sat_raw=s.get('sat_raw', SAT_RAW),
                 days=st.get('days', []))
    return setup, dict(st['calibration'], name=name)


def describe(name):
    """Print what is saved under ``name``."""
    st = load(name); s = st['setup']; c = st['calibration']; i = st['inputs']
    print(f'{name} (created {st.get("created")}, days {", ".join(st.get("days", []))})')
    print(f'  angle {s["angle"]:.4f} deg, dark {s["dark"]}, ROI {s["roi"]}, regions {s["regions"]}')
    print(f'  lambda = {c["coef_nm"][1]:.5f} nm + ({c["coef_nm"][0]:.7f} nm/px) x (px - {c["px0"]:.0f}); '
          f'{c["dE_per_px_meV"]:.3f} meV/px; undulator formula {c["undulator_offset_meV"]:+.1f} meV')
    print(f'  undulator scans {i["undulator_runs"]} ({i["undulator_region"]}), line runs {i["line_runs"]}, '
          f'lines {i["lines_assigned"]}')


# ============================================================================================== 6) loading
def _roi_px(roi, cal):
    """ROI dict whose marana_dim_2 may be given as energy=(e_lo, e_hi) in eV -> pixel slices."""
    roi = dict(roi)
    if 'energy' in roi:
        e = roi.pop('energy')
        roi[D2] = energy_slice(cal, *e)
    return roi


def load_run(run, setup, cal=None, regions=None, roi=None, dark=None, plot=False, vmin=None, vmax=None,
             recompute=False):
    """A run ready for the analysis (lazy): one variable per region, (train_id, marana_dim_1_<region>,
    marana_dim_2) float32, dark subtracted and rotated. Coords per train: E_nominal, E_real (undulator), gmd (hall,
    first pulse), mbar, saturated (lazy); on marana_dim_2: photon_energy, wavelength_nm (if a calibration is known).

    setup:   the NAME of saved settings (setup + calibration), or a setup dict (then cal: dict or name).
    regions: None: the saved ones; a list of names: only those; a dict name -> slice along marana_dim_1: these.
    roi:     None: the saved ROI; dict(marana_dim_1=slice, marana_dim_2=slice) or with energy=(e_lo, e_hi) in eV
             instead of marana_dim_2. The angle cannot be changed (it belongs to the calibration).
    dark:    None: the saved dark run; a run number: this one.
    plot:    show the mean frame of the run (rotated) with ROI and regions: bottom axis photon energy, top axis
             pixel; mean spectrum of each region. vmin, vmax: colour limits (counts); None: 1st / 99.5th percentile.
    recompute: read the per-train values (db/run_coords) and, with plot, the mean frame of the run
             (db/marana_mean) anew and overwrite their caches. Otherwise both come from the cache (seconds).
    Warns (and loads) if the run is from another day than the calibration or its dark from the run table differs."""
    if isinstance(setup, str):
        setup, saved = load_setup(setup)
        cal = saved if cal is None else cal
    if isinstance(cal, str):
        cal = load_setup(cal)[1]
    setup = dict(setup)
    if roi is not None:
        setup['roi'] = _roi_px(roi, cal) if cal else dict(roi)
    if isinstance(regions, dict):
        setup['regions'] = marana.check_regions(regions, setup['roi'])
        names = list(setup['regions'])
    else:
        names = list(setup['regions']) if regions is None else list(regions)
    if dark is not None:
        setup['dark'] = int(dark)
    _check_run(run, setup)

    raw = _fab().marana.load(daq_run=int(run))
    bg = marana.mean_frame(setup['dark'])
    ds = xr.Dataset({k: marana.rotated_roi(raw, setup['angle'], region_roi(setup, k), bg=bg).rename({D1: f'{D1}_{k}'})
                     for k in names})
    ds = ds.assign_coords(_per_train_coords(run, ds.train_id.values, recompute))
    ds = ds.assign_coords(saturated=_saturated(raw, setup, names))
    if cal is not None:
        ds = ds.assign_coords(photon_energy=(D2, energy(cal, ds[D2].values)),
                              wavelength_nm=(D2, wavelength(cal, ds[D2].values)))
        ds.photon_energy.attrs['units'] = 'eV'
    ds.attrs.update(run=int(run), settings=setup.get('name', ''), dark=setup['dark'], angle_deg=setup['angle'],
                    roi=str({k: (v.start, v.stop) for k, v in setup['roi'].items()}),
                    regions=str({k: (setup['regions'][k].start, setup['regions'][k].stop) for k in names}))
    if plot:
        plot_run(run, setup, cal, names, vmin=vmin, vmax=vmax, recompute=recompute)
    return ds


def _check_run(run, setup):
    days = setup.get('days') or []
    day = _day(run)
    if day and days and day not in days:
        print(f'WARNING run {run} is from {day}, the calibration from {", ".join(days)}: check that the setup '
              f'(spectrometer, angle) did not change')
    try:
        import runtable, background
        auto = background.dark_for(int(run), runtable.load(), source='auto')
        if auto is not None and int(auto) != int(setup['dark']):
            print(f'NOTE run {run}: dark {setup["dark"]} is used, the run table gives {auto} (dark=... to change)')
    except Exception:                                                  # noqa
        pass


def plot_run(run, setup, cal, names=None, vmin=None, vmax=None, recompute=False, n_trains=None):
    """Mean frame of ``run`` (cached), dark subtracted, rotated: ROI and regions, bottom axis photon energy, top
    axis pixel; right the row profile with the regions; below the mean spectrum of each region.
    ``run`` may be a list: the mean frames of the runs averaged (each run the same weight).
    n_trains: a run whose full mean frame is not cached yet uses its first n_trains shots (quick look)."""
    import matplotlib.pyplot as plt
    names = list(setup['regions']) if names is None else names
    colors = dict(signal='tab:orange', between='lightgrey', reference='tab:cyan')
    runs = [int(r) for r in np.atleast_1d(run)]
    dark = np.asarray(marana.mean_frame(setup['dark']), 'float32')
    def _mf(r):
        if n_trains and not recompute and not marana._cache_file(r, None).exists():
            return marana.mean_frame(r, n_trains=n_trains)
        return marana.mean_frame(r, recompute=recompute)
    mean = sum(_mf(r) - dark for r in runs) / len(runs)
    full = marana.straighten(mean, setup['angle'], mode='rotate')
    r1, r2 = setup['roi'][D1], setup['roi'][D2]
    pad1, pad2 = 0.25 * (r1.stop - r1.start), 0.1 * (r2.stop - r2.start)
    view = full.sel({D1: slice(r1.start - pad1, r1.stop + pad1), D2: slice(r2.start - pad2, r2.stop + pad2)})
    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[5, 1, 0.12], height_ratios=[3, 1.2], wspace=0.04, hspace=0.05,
                          left=0.07, right=0.93, top=0.88, bottom=0.08)
    ax = fig.add_subplot(gs[0, 0]); axp = fig.add_subplot(gs[0, 1], sharey=ax)
    axs = fig.add_subplot(gs[1, 0], sharex=ax)                       # same x axis as the map
    axc = fig.add_subplot(gs[0, 2])                                  # colorbar in its own column
    v = view.values[np.isfinite(view.values)]
    lo = np.percentile(v, 1) if vmin is None else vmin
    hi = np.percentile(v, 99.5) if vmax is None else vmax
    im = ax.imshow(view.values, origin='lower', aspect='auto', cmap='magma', vmin=lo, vmax=hi,
                   extent=[view[D2].values[0] - 0.5, view[D2].values[-1] + 0.5,
                           view[D1].values[0] - 0.5, view[D1].values[-1] + 0.5])
    ax.add_patch(plt.Rectangle((r2.start, r1.start), r2.stop - r2.start, r1.stop - r1.start, fill=False, ec='r',
                               ls='--', lw=1.5, label='ROI'))
    prof = view.sel({D2: slice(r2.start, r2.stop - 1)}).mean(D2)
    axp.plot(prof.values, prof[D1].values, 'k', lw=1)
    for k in names:
        s = setup['regions'][k]; c = colors.get(k, 'w')
        ax.add_patch(plt.Rectangle((r2.start, s.start), r2.stop - r2.start, s.stop - s.start, fill=False, ec=c, lw=1.5,
                                   label=f'{k} {s.start}:{s.stop}'))
        axp.axhspan(s.start, s.stop, color=c, alpha=0.3)
        spec = full.sel({D1: slice(s.start, s.stop - 1), D2: slice(r2.start, r2.stop - 1)}).mean(D1)
        axs.plot(spec[D2].values, spec.values / max(np.nanmax(spec.values), 1e-9), color=c if k != 'between' else 'grey',
                 lw=1, label=k)
    ax.legend(fontsize=8, loc='upper right')
    ax.set_ylabel(f'{D1} (px)')
    axp.set_title('rows (ROI columns)', fontsize=10)
    axp.tick_params(labelleft=False, labelbottom=False, labeltop=True, top=True, bottom=False)
    axp.xaxis.set_label_position('top'); axp.set_xlabel('mean counts')
    axs.set(ylabel='spectrum / max')
    axs.legend(fontsize=8, loc='upper right')
    # shared x axis: pixel on top of the map, photon energy below the spectrum
    ax.tick_params(labelbottom=False, labeltop=True, top=True, bottom=True)
    ax.xaxis.set_label_position('top'); ax.set_xlabel(f'{D2} (px)')
    axs.tick_params(labelbottom=cal is None)
    if cal is not None:
        sec = axs.secondary_xaxis('bottom', functions=(lambda p: energy(cal, p), lambda e: pixel(cal, e)))
        sec.set_xlabel('photon energy (eV)')
    else:
        axs.set_xlabel(f'{D2} (px)')
    fig.colorbar(im, cax=axc, label='counts (mean over all shots)')
    fig.suptitle(f'{"run " + str(runs[0]) if len(runs) == 1 else "mean of runs " + ", ".join(map(str, runs))}, dark {setup["dark"]}, angle {setup["angle"]:.3f} deg, colour {lo:.1f} .. {hi:.1f}'
                 + (f', settings {setup.get("name")}' if setup.get('name') else ''), fontsize=12)
    return fig


def to_uniform(da, cal, dE=None, dim=D2):
    """Resample ``da`` along ``dim`` onto a uniform, increasing photon-energy grid (linear interpolation, lazy if
    ``da`` is lazy) for FFT / Hilbert transforms in energy. dE None: the smallest |dE/dpx| in the range."""
    da = da.drop_vars([c for c in da.coords if c != dim and da[c].dims == (dim,)])   # photon_energy, wavelength_nm
    px = da[dim].values.astype(float)
    e = energy(cal, px)
    dE = float(np.min(np.abs(np.diff(e)))) if dE is None else dE
    grid = np.arange(e.min(), e.max() + dE / 2, dE)
    pg = np.clip(pixel(cal, grid), px.min(), px.max())             # rounding at the ends: stay inside (no NaN)
    out = da.interp({dim: pg}, method='linear')
    out = out.assign_coords({dim: grid}).rename({dim: 'photon_energy'})
    out.photon_energy.attrs = dict(units='eV')
    out.attrs = dict(da.attrs, energy_cal=cal.get('name', ''), dE_eV=dE)
    return out
