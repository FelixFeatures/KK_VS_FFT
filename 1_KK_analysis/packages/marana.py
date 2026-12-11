"""marana.py -- Marana camera (2048 x 2048, uint16) helpers.

    import marana
    m = marana.mean_frame(58298)                 # mean over all shots of run 58298, DataArray (marana_dim_1, marana_dim_2)
    bg = marana.mean_frame(58313)                # a dark run -> the background frame
    m = marana.mean_frame(58298, n_trains=100)   # first 100 shots only

Computed with dask on the cluster FAB sets up (on max-jhub: local dask cluster on the jhub node; on a Maxwell
submission node: SLURM workers). Integer frames are summed exactly as uint64 (~7 GB/s on jhub: 58298, 103 GB, in
~15 s); float frames (may contain NaN at file boundaries) are averaged with NaNs skipped.
"""
import numpy as np
import xarray as xr

import paths

CACHE = paths.DB / 'marana_mean'
DIMS = ('marana_dim_1', 'marana_dim_2')


def _cache_file(run, n_trains):
    return CACHE / f'marana_mean_run{run}{"" if n_trains is None else f"_n{int(n_trains)}"}.npz'


def get_client():
    """The dask client FAB started (setup cell); if there is none (kernel restarted without the setup cell, cluster
    crashed), a new local one: 5 workers x 7 threads, as FAB on jhub."""
    from dask.distributed import default_client, Client
    try:
        return default_client()
    except ValueError:
        print('no dask client found (FAB): starting a local one, 5 workers x 7 threads')
        return Client(n_workers=5, threads_per_worker=7)


def mean_frame(run, n_trains=None, cache=True, recompute=False):
    """Mean Marana frame (float32) of ``run`` over all shots (or the first ``n_trains``).

    The result is cached on GPFS in db/marana_mean/marana_mean_run<run>[_n<N>].npz; ``cache=False`` recomputes and
    does not write; ``recompute=True`` recomputes and overwrites the cache. attrs: run, n_trains (shots averaged).
    """
    run = int(run)
    f = _cache_file(run, n_trains)
    if cache and f.exists() and not recompute:
        z = np.load(f)
        return xr.DataArray(z['mean'], dims=DIMS, coords={DIMS[0]: z['dim_1'], DIMS[1]: z['dim_2']},
                            name='marana_mean', attrs={'run': run, 'n_trains': int(z['n_trains']), 'cached': str(f)})

    from fab.magic import config, beamtime, fl26tas  # noqa: F401  (fab needs config/beamtime imported first)
    m = fl26tas.marana.load(daq_run=run)
    if n_trains is not None:
        m = m.isel(train_id=slice(0, int(n_trains)))
    n = m.sizes['train_id']
    if np.issubdtype(m.dtype, np.integer):
        mean = (m.sum('train_id', dtype='uint64') / n).astype('float32')
    else:
        mean = m.astype('float64').mean('train_id', skipna=True).astype('float32')
    try:                                                 # on the dask cluster with a progress bar
        from dask.distributed import default_client, progress
        client = default_client()
    except (ImportError, ValueError):                    # no distributed client: plain compute
        client = None
    if client is None:
        mean = mean.compute()
    else:
        print(f'mean frame of run {run}: reading {n} shots (first time, then cached)')
        fut = client.compute(mean)
        progress(fut)
        mean = fut.result()
    mean = mean.drop_vars([c for c in mean.coords if c not in DIMS])
    mean.name = 'marana_mean'
    mean.attrs = {'run': run, 'n_trains': int(n)}
    if cache:
        import os
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f'{f.stem}.tmp{os.getpid()}.npz')          # new file + rename (atomic overwrite)
        np.savez(tmp, mean=mean.values, dim_1=mean[DIMS[0]].values, dim_2=mean[DIMS[1]].values, n_trains=n)
        os.replace(tmp, f)
    return mean


# --- spectrometer tilt: shear (energy axis only) or full rotation ------------------------------------------------------
#
# Convention: ``angle_deg`` is the tilt of a line of constant photon energy in the raw frame, i.e. such a line runs
#     dim_1 = const + tan(angle) * (dim_2 - c2)            (pixel indices; positive angle: rises with dim_2)
# Both corrections turn this line into a row (constant dim_1). Output pixel (y, x), relative to the centre (c1, c2), is
# taken from the input at
#     shear : y_in = y + x tan(a),            x_in = x                       (only dim_1 moves: energy axis)
#     rotate: y_in = y cos(a) + x sin(a),     x_in = x cos(a) - y sin(a)     (both axes)
# The shear is the energy part of the rotation (up to the factor cos(a) in the dispersion, absorbed by the pixel->eV
# calibration). Pixels whose source lies outside the frame become NaN.

def _shear_frames(a, angle_deg, center=None):
    """Shear along dim_1 (axis -2) of frames ``a`` (..., n1, n2). Linear interpolation along dim_1 only, which for a
    pure shift equals redistributing each pixel's counts uniformly: counts are conserved, no negative values."""
    a = np.asarray(a, dtype='float32')
    n1, n2 = a.shape[-2:]
    c2 = (n2 - 1) / 2 if center is None else center[1]
    s = (np.arange(n2) - c2) * np.tan(np.deg2rad(angle_deg))          # shift (dim_1 pixels) per column
    y = np.arange(n1)[:, None] + s[None, :]                            # input row of output pixel (i, j)
    y0 = np.floor(y).astype(np.intp)
    f = (y - y0).astype('float32')
    valid = (y0 >= 0) & (y0 <= n1 - 2)
    y0 = np.clip(y0, 0, n1 - 2)
    cols = np.arange(n2)[None, :]
    flat = a.reshape(-1, n1, n2)
    out = np.empty_like(flat)
    for k in range(flat.shape[0]):                                     # frame by frame: keeps the memory small
        fr = flat[k]
        out[k] = np.where(valid, (1 - f) * fr[y0, cols] + f * fr[y0 + 1, cols], np.nan)
    return out.reshape(a.shape)


def _rotate_frames(a, angle_deg, center=None, order=1):
    """Rotation of frames ``a`` (..., n1, n2) about ``center`` (c1, c2) (default: frame centre), scipy
    affine_transform with spline ``order`` (1 = bilinear: no ringing, no negative values)."""
    from scipy import ndimage
    a = np.asarray(a, dtype='float32')
    n1, n2 = a.shape[-2:]
    k = angle_deg / 90
    if k == round(k) and center is None and n1 == n2:                 # multiple of 90 deg about the centre: exact,
        return np.ascontiguousarray(np.rot90(a, int(round(k)) % 4, axes=(-2, -1)))   # pixels only move, no NaN
    ctr = np.array([(n1 - 1) / 2, (n2 - 1) / 2] if center is None else center, dtype='float64')
    t = np.deg2rad(angle_deg)
    M = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])   # input = M @ output + offset
    offset = ctr - M @ ctr
    flat = a.reshape(-1, n1, n2)
    out = np.empty_like(flat)
    for k in range(flat.shape[0]):
        ndimage.affine_transform(flat[k], M, offset=offset, order=order, mode='constant', cval=np.nan,
                                 output=out[k], prefilter=order > 1)
    return out.reshape(a.shape)


def straighten(da, angle_deg, mode='shear', center=None, order=1):
    """Correct the spectrometer tilt of Marana frames ``da`` (DataArray with dims ..., marana_dim_1, marana_dim_2;
    lazy or not, single frame or a stack of shots). Returns float32 frames of the same shape and coords (lazy if
    ``da`` is lazy; dask works shot block by shot block).

    mode='shear':  shift each column along dim_1 (energy axis only, counts conserved, dim_2 untouched)
    mode='rotate': full rotation (both axes, bilinear for order=1); multiples of 90 deg are exact (np.rot90).
                   After 90/270 deg the energy axis is marana_dim_2 (the dim names stay, they are pixel axes)
    mode=None or angle_deg=0: unchanged (cast to float32)
    angle_deg: tilt of a line of constant energy, dim_1 = const + tan(angle) * (dim_2 - c2)
    center: (c1, c2) pixel index of the pivot, default the frame centre (shear uses only c2)
    """
    da = da.astype('float32')
    if mode is None or angle_deg == 0:
        return da
    if mode == 'shear':
        fn, kw = _shear_frames, dict(angle_deg=angle_deg, center=center)
    elif mode == 'rotate':
        fn, kw = _rotate_frames, dict(angle_deg=angle_deg, center=center, order=order)
    else:
        raise ValueError(f"mode must be 'shear', 'rotate' or None, not {mode!r}")
    if da.chunks is not None:
        da = da.chunk({DIMS[0]: -1, DIMS[1]: -1})                     # whole frames per block
        import sys
        import cloudpickle                                             # dask workers cannot import packages/marana:
        cloudpickle.register_pickle_by_value(sys.modules[__name__])    # send these functions by value
    out = xr.apply_ufunc(fn, da, kwargs=kw, input_core_dims=[list(DIMS)], output_core_dims=[list(DIMS)],
                         dask='parallelized', output_dtypes=[np.float32], keep_attrs=True)
    out.attrs.update(tilt_mode=mode, tilt_angle_deg=float(angle_deg),
                     tilt_center='frame centre' if center is None else str(tuple(center)))
    return out.transpose(*da.dims)


# --- rotated ROI: read only the part of the chip that ends up in the ROI ----------------------------------------------

def _rot_matrix(angle_deg):
    t = np.deg2rad(angle_deg)
    M = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])     # input = M @ (output - c) + c
    return np.round(M, 12)                                               # exact 0/1 at multiples of 90 deg


def _slice_bounds(s, n):
    start, stop, _ = s.indices(n)
    return start, stop


def raw_window(roi, angle_deg, shape=(2048, 2048), margin=2):
    """Raw-chip window (dict of slices) that holds every pixel the rotated ``roi`` needs (bilinear: +- margin px).
    ``roi``: dict(marana_dim_1=slice, marana_dim_2=slice) in the frame rotated by ``angle_deg`` about the chip
    centre (full-chip pixel index)."""
    n1, n2 = shape
    (y0, y1), (x0, x1) = _slice_bounds(roi[DIMS[0]], n1), _slice_bounds(roi[DIMS[1]], n2)
    c = np.array([(n1 - 1) / 2, (n2 - 1) / 2])
    corners = np.array([[y, x] for y in (y0, y1 - 1) for x in (x0, x1 - 1)], float)
    src = (corners - c) @ _rot_matrix(angle_deg).T + c
    lo = np.clip(np.floor(src.min(0) + 1e-9).astype(int) - margin, 0, [n1, n2])
    hi = np.clip(np.ceil(src.max(0) - 1e-9).astype(int) + 1 + margin, 0, [n1, n2])
    return {DIMS[0]: slice(int(lo[0]), int(hi[0])), DIMS[1]: slice(int(lo[1]), int(hi[1]))}


def _rotate_roi_block(a, M, offset, out_shape, order):
    from scipy import ndimage
    a = np.asarray(a, dtype='float32')
    flat = a.reshape(-1, *a.shape[-2:])
    out = np.empty((flat.shape[0], *out_shape), dtype='float32')
    for k in range(flat.shape[0]):
        ndimage.affine_transform(flat[k], M, offset=offset, output_shape=out_shape, order=order, mode='constant',
                                 cval=np.nan, output=out[k], prefilter=order > 1)
    return out.reshape(*a.shape[:-2], *out_shape)


def rotated_roi(frames, angle_deg, roi, bg=None, margin=2, order=1):
    """Frames rotated by ``angle_deg`` (convention of ``straighten``, pivot = chip centre), but only the ``roi`` of
    the rotated frame is computed, from the raw window it needs (``raw_window``). Same pixels as
    ``straighten(frames, angle_deg, 'rotate').isel(**roi)``, but only the window is cut out and interpolated.

    frames: DataArray (..., marana_dim_1, marana_dim_2) over the FULL chip, lazy or not (e.g. fl26tas.marana.load).
    bg:     background frame (full chip) subtracted on the window before rotating; None: none.
    roi:    dict(marana_dim_1=slice, marana_dim_2=slice) in rotated full-chip pixel index; the result carries these
            coordinates. Pixels whose source lies outside the chip are NaN.
    """
    n1, n2 = frames.sizes[DIMS[0]], frames.sizes[DIMS[1]]
    win = raw_window(roi, angle_deg, (n1, n2), margin)
    (y0, y1), (x0, x1) = _slice_bounds(roi[DIMS[0]], n1), _slice_bounds(roi[DIMS[1]], n2)
    r0, q0 = win[DIMS[0]].start, win[DIMS[1]].start

    sub = frames.isel(**win).astype('float32')
    if bg is not None:
        sub = sub - np.asarray(bg, dtype='float32')[win[DIMS[0]], win[DIMS[1]]]
    sub = sub.transpose(..., *DIMS)

    M = _rot_matrix(angle_deg)
    c = np.array([(n1 - 1) / 2, (n2 - 1) / 2])
    offset = M @ (np.array([y0, x0]) - c) + c - np.array([r0, q0])    # local output index -> local window index
    out_shape = (y1 - y0, x1 - x0)
    lead = sub.dims[:-2]
    coords = {d: sub[d] for d in lead if d in sub.coords}
    coords.update({DIMS[0]: np.arange(y0, y1), DIMS[1]: np.arange(x0, x1)})

    data = sub.data
    if hasattr(data, 'map_blocks') and not isinstance(data, np.ndarray):              # dask: block by block
        import sys
        import cloudpickle
        cloudpickle.register_pickle_by_value(sys.modules[__name__])                   # workers cannot import us
        data = data.rechunk({data.ndim - 2: -1, data.ndim - 1: -1})
        out = data.map_blocks(_rotate_roi_block, M, offset, out_shape, order, dtype=np.float32,
                              chunks=data.chunks[:-2] + ((out_shape[0],), (out_shape[1],)))
    else:
        out = _rotate_roi_block(data, M, offset, out_shape, order)
    res = xr.DataArray(out, dims=sub.dims, coords=coords, name='marana_roi')
    res.attrs = dict(angle_deg=float(angle_deg), roi=str({k: (v.start, v.stop) for k, v in roi.items()}),
                     raw_window=str({k: (v.start, v.stop) for k, v in win.items()}))
    return res


# ----------------------------------------------------------------------------- regions along marana_dim_1 (rotated)
REGIONS = ('signal', 'between', 'reference')    # signal lobe (through the gas), gap, reference lobe (past the gas)


def check_regions(regions, roi=None):
    """regions: dict name -> slice along marana_dim_1 (rotated frame), e.g. dict(signal=slice(1130, 1320),
    between=slice(1320, 1505), reference=slice(1505, 1540)); every entry optional. Warns if a region lies
    outside the dim_1 range of ``roi`` or two regions overlap. Returns the regions as dict of slices."""
    regions = {k: v for k, v in (regions or {}).items() if v is not None}
    for k, s in regions.items():
        if not isinstance(s, slice) or s.start is None or s.stop is None or s.stop <= s.start:
            raise ValueError(f'region {k}: give slice(start, stop) along {DIMS[0]}, got {s!r}')
        if roi is not None and roi.get(DIMS[0]) is not None:
            r = roi[DIMS[0]]
            if (r.start is not None and s.start < r.start) or (r.stop is not None and s.stop > r.stop):
                print(f'WARNING region {k} {DIMS[0]} {s.start}:{s.stop} is not inside the ROI {r.start}:{r.stop}: '
                      f'only the overlap is in the loaded data')
    items = sorted(regions.items(), key=lambda kv: kv[1].start)
    for (a, sa), (b, sb) in zip(items[:-1], items[1:]):
        if sb.start < sa.stop:
            print(f'WARNING regions {a} and {b} overlap ({sa.start}:{sa.stop}, {sb.start}:{sb.stop})')
    return regions


def split_regions(da, regions):
    """Cut ``da`` (..., marana_dim_1, marana_dim_2) into the regions along marana_dim_1 (label based, the stop row
    excluded as for isel). Returns Dataset: one variable per region with its own dim marana_dim_1_<region>."""
    out = {}
    for k, s in check_regions(regions).items():
        sub = da.sel({DIMS[0]: slice(s.start, s.stop - 1)})
        out[k] = sub.rename({DIMS[0]: f'{DIMS[0]}_{k}'})
    ds = xr.Dataset(out)
    ds.attrs = dict(da.attrs, regions=str({k: (s.start, s.stop) for k, s in regions.items() if s is not None}))
    return ds
