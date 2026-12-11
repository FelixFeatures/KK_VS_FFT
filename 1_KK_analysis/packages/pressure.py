"""pressure.py -- shots binned by the measured gas pressure, pooled over runs (08.12.2026).

Every shot gets the pressure of the finest measurement there is: FAB `mbar_target` (gauge read ~1 Hz, i.e. every
~10 trains, resolution 0.076 mbar, noise ~0.3 mbar; written only on change). Then ONE pass per run sums the rotated,
dark-subtracted ROI per FINE pressure bin (default 0.1 mbar), cached like energy_cal.intensity_sums. Any coarser
pressure grid, over any set of runs, is then a sum of these fine bins (milliseconds, no new read):

    import pressure as pr
    p = pr.shot_pressure(58402)                                  # per shot (train), mbar; mode='ffill' | 'interp'
    s = pr.pressure_sums(58402, SETUP)                           # one run: sums per fine bin (cached)
    b = pr.bin_runs([58404, 58403, 58400, 58401, 58402], SETUP, edges=np.arange(0, 120, 5))
    m = pr.mean_frames(b)                                        # (pbin, marana_dim_1, marana_dim_2), mean per shot
    spec = pr.region_spectra(b, SETUP, 'between')                # (pbin, marana_dim_2), mean per shot, rows summed

Same rules as energy_cal (decided 08.12.): every shot after SKIP, saturated shots KEPT (only counted), dark = the
setup's dark run, no intensity window, no normalisation. All runs of one bin_runs call must share the setup (ROI,
angle, dark). No-gas runs read about -0.7 mbar (zero offset of the gauge): they land in a bin below 0, not at 0.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr

import paths
import marana
import energy_cal as ec

D1, D2 = 'marana_dim_1', 'marana_dim_2'
FINE = 0.1                           # mbar: width of the stored fine bins
CHANNEL = 'mbar_target'              # FAB channel of the gas pressure (fab_config.yaml)


# --- pressure per shot -------------------------------------------------------------------------------------------------

def readings(run):
    """The pressure readings of ``run`` as written by the DAQ: pd.Series mbar indexed by train_id (one entry per
    change of the value, sorted, duplicates removed)."""
    da = getattr(ec._fab(), CHANNEL).load(daq_run=int(run)).compute()
    for d in [d for d in da.dims if d != 'train_id']:
        da = da.isel({d: 0})
    s = pd.Series(np.asarray(da.values, float), index=np.asarray(da.train_id.values)).sort_index()
    return s[~s.index.duplicated(keep='last')]


def shot_pressure(run, tid=None, mode='ffill', smooth=None):
    """Pressure (mbar) per train of ``run`` on the trains ``tid`` (None: the Marana trains of the run).
    mode 'ffill': each shot gets the last reading before it (the value as measured; = energy_cal.train_info);
          'interp': linear in train_id between consecutive readings (finer in time, same measurements).
    smooth: None, or a centred rolling mean over this many readings before assigning (noise ~0.3 mbar per reading)."""
    if tid is None:
        tid = ec._fab().marana.load(daq_run=int(run)).train_id.values
    tid = np.asarray(tid)
    if mode == 'ffill' and not smooth:
        return np.asarray(ec.train_info(run, tid)['mbar'], float)    # cached in db/run_coords/
    s = readings(run)
    if smooth:
        s = s.rolling(int(smooth), center=True, min_periods=1).mean()
    if mode == 'ffill':
        return s.reindex(tid, method='ffill').bfill().values
    if mode == 'interp':
        return np.interp(tid.astype(float), s.index.values.astype(float), s.values)
    raise ValueError(f"mode must be 'ffill' or 'interp', got {mode!r}")


# --- one pass per run: sums per fine pressure bin --------------------------------------------------------------------

def _sum_block_p(block, pid, bg, M, offset, out_shape, thr):
    """Worker: one chunk of raw windows -> {fine pressure bin: sum of the rotated ROI}, shots and saturated shots per
    bin (saturated shots are summed like all others). pid = fine bin per shot, -1 = left out (SKIP)."""
    from scipy import ndimage                       # self-contained: workers cannot import packages/
    blk = np.asarray(block)
    sat = blk.reshape(blk.shape[0], -1).max(1) >= thr
    sums, n, nsat = {}, {}, {}
    out = np.empty(out_shape, 'float32')
    for i in np.where(pid >= 0)[0]:
        ndimage.affine_transform(blk[i].astype('float32') - bg, M, offset=offset, output_shape=out_shape, order=1,
                                 mode='constant', cval=np.nan, output=out, prefilter=False)
        k = int(pid[i])
        if k not in sums:
            sums[k] = np.zeros(out_shape, 'float64'); n[k] = 0; nsat[k] = 0
        sums[k] += np.nan_to_num(out); n[k] += 1; nsat[k] += int(sat[i])
    return sums, n, nsat


def sums_dir(run, setup, fine=FINE, mode='ffill', smooth=None, skip=None, n_trains=None):
    skip = ec.SKIP if skip is None else skip
    d = ec._sums_dir(run, setup, skip)
    tag = f'{d.name}_p{mode}{"_s" + str(int(smooth)) if smooth else ""}_f{fine:g}' + (f'_n{int(n_trains)}' if n_trains else '')
    return paths.DB / 'run_sums_p' / tag


def pressure_sums(run, setup, fine=FINE, mode='ffill', smooth=None, skip=None, recompute=False, verbose=True,
                  n_trains=None):
    """Sums of the rotated, dark-subtracted ROI of ``run`` per fine pressure bin [k*fine, (k+1)*fine) mbar, the
    pressure per shot from shot_pressure(mode, smooth). The first ``skip`` shots (ec.SKIP) are left out, saturated
    shots are kept and counted. One pass over the frames, cached in db/run_sums_p/ (key: run, ROI, angle, dark, skip,
    mode, smooth, fine). n_trains: only the first n_trains shots (quick test; own cache folder).
    Returns Dataset: sum (group, marana_dim_1, marana_dim_2) float32 [memory-mapped]; per group pbin (k), p_lo, p_hi,
    p_mean (mean pressure of its shots), n_shots, n_saturated; per shot (dim shot): train_id, mbar, used."""
    skip = ec.SKIP if skip is None else skip
    d = sums_dir(run, setup, fine, mode, smooth, skip, n_trains)
    if recompute or not (d / 'meta.json').exists():
        _compute(run, setup, fine, mode, smooth, skip, d, verbose, n_trains)
    meta = json.loads((d / 'meta.json').read_text())
    S = np.load(d / 'sums.npy', mmap_mode='r')
    z = np.load(d / 'shots.npz')
    g = pd.DataFrame(meta['groups'])
    ds = xr.Dataset({'sum': (('group', D1, D2), S),
                     'mbar': ('shot', z['mbar']), 'used': ('shot', z['used'])},
                    coords={'group': np.arange(len(g)), D1: np.arange(*meta['d1']), D2: np.arange(*meta['d2']),
                            'train_id': ('shot', z['train_id']), **{c: ('group', g[c].values) for c in g.columns}})
    ds.attrs.update(run=int(run), fine=fine, mode=mode, smooth=smooth or 0, skip=skip, n_trains=meta['n_trains'])
    return ds


def _compute(run, setup, fine, mode, smooth, skip, d, verbose, n_trains=None):
    import dask
    import cloudpickle
    t0 = time.time()
    raw = ec._fab().marana.load(daq_run=int(run))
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

    sub = raw.isel(**win).transpose('train_id', D1, D2)
    tid = sub.train_id.values
    p = shot_pressure(run, tid, mode, smooth)
    pos, _, _ = ec.steps(ec.train_info(run, tid)['E_nominal'])        # SKIP after start / undulator changes
    used = (pos >= skip) & np.isfinite(p)
    pid = np.where(used, np.floor(np.nan_to_num(p) / fine).astype(int), -1)
    k0 = int(pid[used].min()) if used.any() else 0
    pid = np.where(used, pid - k0, -1)                                  # >= 0 for the workers

    cloudpickle.register_pickle_by_value(sys.modules[__name__])        # workers cannot import packages/
    data = sub.data.rechunk({1: -1, 2: -1})
    blocks = data.to_delayed().ravel()
    ce = np.r_[0, np.cumsum(data.chunks[0])]
    bgd = dask.delayed(bg, pure=True)
    thr = ec.SAT_FRAC * setup.get('sat_raw', ec.SAT_RAW)
    tasks = [dask.delayed(_sum_block_p)(b, pid[ce[i]:ce[i + 1]], bgd, M, offset, out_shape, thr)
             for i, b in enumerate(blocks)]
    acc, cnt, cs = {}, {}, {}

    def _add(res):
        s_, n_, ns_ = res
        for k, v in s_.items():
            if k in acc:
                acc[k] += v; cnt[k] += n_[k]; cs[k] += ns_[k]
            else:
                acc[k] = v; cnt[k] = n_[k]; cs[k] = ns_[k]
    if verbose:
        print(f'run {run}: one pass over {len(tid)} shots, binned by pressure ({fine:g} mbar, {mode}'
              f'{", smooth " + str(smooth) if smooth else ""}; {len(tasks)} chunks; first time, then cached)', flush=True)
    try:
        from dask.distributed import default_client, as_completed
        client = default_client()
        for f, res in as_completed(client.compute(tasks), with_results=True):
            _add(res); f.release()
    except (ImportError, ValueError):
        for res in dask.compute(*tasks):
            _add(res)

    keys = sorted(acc)
    kk = np.array(keys) + k0
    pm = [float(np.mean(p[pid == k])) for k in keys]
    groups = dict(pbin=kk.tolist(), p_lo=(kk * fine).tolist(), p_hi=((kk + 1) * fine).tolist(), p_mean=pm,
                  n_shots=[int(cnt[k]) for k in keys], n_saturated=[int(cs[k]) for k in keys])
    meta = dict(run=int(run), n_trains=int(len(tid)), d1=[y0, y1], d2=[x0, x1], fine=fine, mode=mode,
                smooth=smooth or 0, skip=skip, channel=CHANNEL,
                setup=dict(angle=setup['angle'], dark=setup['dark'], roi={k: [v.start, v.stop] for k, v in roi.items()}),
                groups=groups)
    d.mkdir(parents=True, exist_ok=True)
    S = np.stack([acc[k] for k in keys]).astype('float32') if keys else np.zeros((0, *out_shape), 'float32')
    tmp = d / f'sums.tmp{os.getpid()}.npy'
    np.save(tmp, S); os.replace(tmp, d / 'sums.npy')
    tmp = d / f'shots.tmp{os.getpid()}.npz'
    np.savez(tmp, train_id=tid, mbar=p, used=used); os.replace(tmp, d / 'shots.npz')
    tmp = d / f'meta.tmp{os.getpid()}.json'
    tmp.write_text(json.dumps(meta, indent=1)); os.replace(tmp, d / 'meta.json')
    if verbose:
        print(f'run {run}: {int(sum(cnt.values()))} shots in {len(keys)} pressure bins '
              f'{kk.min() * fine:.1f} .. {(kk.max() + 1) * fine:.1f} mbar, {int(sum(cs.values()))} saturated (kept)  '
              f'[{time.time() - t0:.0f} s] -> {d.name}', flush=True)


# --- pooling over runs ------------------------------------------------------------------------------------------------

def bin_runs(runs, setup, edges, fine=FINE, mode='ffill', smooth=None, skip=None, recompute=False, verbose=True):
    """Shots of all ``runs`` pooled into the pressure bins ``edges`` (mbar, increasing): a fine bin goes to the bin
    that contains its centre (edges on the fine grid: exact). Runs are read once each (pressure_sums, cached).
    Returns Dataset: sum (pbin, marana_dim_1, marana_dim_2) float64, n_shots, n_saturated, p_mean (shot-weighted mean
    pressure), p_lo / p_hi (the edges), runs (comma-separated runs that contribute); empty bins are dropped."""
    edges = np.asarray(edges, float)
    nb = len(edges) - 1
    S = None
    n = np.zeros(nb, int); ns = np.zeros(nb, int); psum = np.zeros(nb)
    who = [set() for _ in range(nb)]
    for r in runs:
        ds = pressure_sums(r, setup, fine, mode, smooth, skip, recompute, verbose)
        centre = 0.5 * (ds.p_lo.values + ds.p_hi.values)
        b = np.searchsorted(edges, centre, side='right') - 1
        ok = (b >= 0) & (b < nb)
        if S is None:
            S = np.zeros((nb, ds.sizes[D1], ds.sizes[D2]))
            c1, c2 = ds[D1].values, ds[D2].values
        for gi in np.where(ok)[0]:
            k = b[gi]
            S[k] += np.asarray(ds['sum'].values[gi], 'float64')
            n[k] += int(ds.n_shots.values[gi]); ns[k] += int(ds.n_saturated.values[gi])
            psum[k] += float(ds.p_mean.values[gi]) * int(ds.n_shots.values[gi])
            who[k].add(int(r))
    keep = n > 0
    return xr.Dataset({'sum': (('pbin', D1, D2), S[keep]), 'n_shots': ('pbin', n[keep]),
                       'n_saturated': ('pbin', ns[keep]), 'p_mean': ('pbin', psum[keep] / n[keep]),
                       'p_lo': ('pbin', edges[:-1][keep]), 'p_hi': ('pbin', edges[1:][keep]),
                       'runs': ('pbin', [','.join(map(str, sorted(w))) for w, k in zip(who, keep) if k])},
                      coords={'pbin': np.arange(keep.sum()), D1: c1, D2: c2},
                      attrs=dict(fine=fine, mode=mode, smooth=smooth or 0, edges=list(map(float, edges))))


def mean_frames(binned):
    """Mean frame per shot in each pressure bin: (pbin, marana_dim_1, marana_dim_2)."""
    return binned['sum'] / binned.n_shots


def region_spectra(binned, setup, region):
    """Mean spectrum per shot of ``region`` (its rows summed) in each pressure bin: (pbin, marana_dim_2)."""
    s = setup['regions'][region]
    return binned['sum'].sel({D1: slice(s.start, s.stop - 1)}).sum(D1) / binned.n_shots
