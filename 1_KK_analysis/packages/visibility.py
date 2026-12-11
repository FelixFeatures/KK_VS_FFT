"""visibility.py -- fringe visibility per measured-pressure bin, single shots and k-shot averages (10.12.2026).

Definition (deck slide 13, KKR_V0.pptx): per energy column E, FFT along the rows y of one region (x Hann along y):
    c_0(y)  = iFFT[F . W_0],     c_+1(y) = iFFT[F . W_+1] exp(-2 pi i f1 y)
    W_0, W_+1: Hann windows of the same width around f = 0 and f = f1 (one f1 for all runs); no window along time.
    coherent  V   = 2 |sum c_+1| / sum c_0      (sum over rows y and shots: the definition, independent of k)
    per group V_k = 2 sum |c_+1| / sum c_0      (|.| per group of k averaged shots; noise-biased, -> V for large k)
A group = the mean frame of k consecutive used shots of one run (k = 1: single shots); it goes into the fine pressure
bin (as packages/pressure.py, 'ffill' gauge reading) of its mean pressure. Same data rules as pressure.py / KK:
every shot after SKIP, saturated kept, no window, no normalisation. Groups are formed inside chunks of `chunk` shots;
shots left over at a chunk end (< k) are counted ('left').

    import visibility as vis
    v = vis.visibility_sums(58402, SETUP, 'between', f1=0.18, width=0.06, ks=(1, 2, 3, 4, 5))   # cached
    v['k1_S0'], v['k1_S1'], v['k1_A1'], v['k1_p'], v['k1_n'], v['px']

One pass per run (~50 s for 10k shots on jhub), cached in db/visibility_p/<run>_<key>/.
"""
import json
import os
import sys
import time

import numpy as np

import paths
import marana
import energy_cal as ec
import pressure as pr

D1, D2 = 'marana_dim_1', 'marana_dim_2'


def _vis_block(block, pid, used, bg, M, offset, out_shape, r0, r1, f1, width, ks):
    """Worker (numpy / scipy only): rotate each used shot, cut the region rows; per k: mean of k consecutive used
    shots -> FFT along y (x Hann) -> c_0, c_+1 summed over y -> sums per fine pressure bin (floor of the group mean)."""
    import numpy as np
    from scipy import ndimage
    blk = np.asarray(block)
    idx = np.where(used)[0]
    frames = np.empty((len(idx), r1 - r0, out_shape[1]), 'float32')
    out = np.empty(out_shape, 'float32')
    for j, i in enumerate(idx):
        ndimage.affine_transform(blk[i].astype('float32') - bg, M, offset=offset, output_shape=out_shape, order=1,
                                 mode='constant', cval=np.nan, output=out, prefilter=False)
        frames[j] = np.nan_to_num(out[r0:r1])
    ny = r1 - r0
    fr = np.fft.fftfreq(ny)
    han = lambda c: np.where(np.abs(fr - c) <= width / 2, 0.5 * (1 + np.cos(2 * np.pi * (fr - c) / width)), 0.0)
    W0, W1 = han(0.0), han(f1)
    hy = np.hanning(ny)[:, None]
    demod = np.exp(-2j * np.pi * f1 * np.arange(ny))[:, None]
    res = {}
    for k in ks:
        ng = len(idx) // k
        acc = {}
        for g in range(ng):
            F = np.fft.fft(frames[g * k:(g + 1) * k].mean(0) * hy, axis=0)
            c0 = np.real(np.fft.ifft(F * W0[:, None], axis=0)).sum(0)
            c1 = (np.fft.ifft(F * W1[:, None], axis=0) * demod).sum(0)
            b = int(np.floor(np.mean(pid[idx[g * k:(g + 1) * k]])))
            if b not in acc:
                acc[b] = [np.zeros(out_shape[1]), np.zeros(out_shape[1], complex), np.zeros(out_shape[1]), 0]
            a = acc[b]
            a[0] += c0; a[1] += c1; a[2] += np.abs(c1); a[3] += 1
        res[k] = (acc, len(idx) - ng * k)
    return res


def sums_dir(run, setup, region, f1, width, ks, chunk, fine=pr.FINE, skip=None):
    skip = ec.SKIP if skip is None else skip
    rs = setup['regions'][region]
    d = ec._sums_dir(run, setup, skip)
    return paths.DB / 'visibility_p' / (f'{d.name}_{region}{rs.start}-{rs.stop}_f{f1:g}_w{width:g}'
                                        f'_k{"".join(map(str, ks))}_c{chunk}_p{fine:g}')


def visibility_sums(run, setup, region='between', f1=0.18, width=0.06, ks=(1, 2, 3, 4, 5), chunk=600,
                    fine=pr.FINE, skip=None, recompute=False, verbose=True):
    """Sums per fine pressure bin for the fringe visibility of ``region`` of ``run`` (see the module docstring).
    Returns dict: px (marana_dim_2 columns), and per k: k{k}_p (bin lower edge, mbar), k{k}_n (groups),
    k{k}_S0 (bin, px) sum c_0, k{k}_S1 (bin, px) complex sum c_+1, k{k}_A1 (bin, px) sum |c_+1|, k{k}_left."""
    skip = ec.SKIP if skip is None else skip
    d = sums_dir(run, setup, region, f1, width, ks, chunk, fine, skip)
    if recompute or not (d / 'sums.npz').exists():
        _compute(run, setup, region, f1, width, ks, chunk, fine, skip, d, verbose)
    z = np.load(d / 'sums.npz')
    return {k: z[k] for k in z.files}


def _compute(run, setup, region, f1, width, ks, chunk, fine, skip, d, verbose):
    import dask
    import cloudpickle
    t0 = time.time()
    raw = ec._fab().marana.load(daq_run=int(run))
    n1, n2 = raw.sizes[D1], raw.sizes[D2]
    roi = setup['roi']
    win = marana.raw_window(roi, setup['angle'], (n1, n2))
    (y0, y1), (x0, x1) = roi[D1].indices(n1)[:2], roi[D2].indices(n2)[:2]
    M = marana._rot_matrix(setup['angle'])
    c = np.array([(n1 - 1) / 2, (n2 - 1) / 2])
    offset = M @ (np.array([y0, x0]) - c) + c - np.array([win[D1].start, win[D2].start])
    out_shape = (y1 - y0, x1 - x0)
    rs = setup['regions'][region]
    r0, r1 = rs.start - y0, rs.stop - y0
    bg = np.asarray(marana.mean_frame(setup['dark']), 'float32')[win[D1], win[D2]]
    sub = raw.isel(**win).transpose('train_id', D1, D2)
    tid = sub.train_id.values
    p = pr.shot_pressure(run, tid, 'ffill', None)
    pos, _, _ = ec.steps(ec.train_info(run, tid)['E_nominal'])
    used = (pos >= skip) & np.isfinite(p)
    pidx = np.where(used, p / fine, 0.0)
    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    data = sub.data.rechunk({0: chunk, 1: -1, 2: -1})
    ce = np.r_[0, np.cumsum(data.chunks[0])]
    bgd = dask.delayed(bg, pure=True)
    tasks = [dask.delayed(_vis_block)(b, pidx[ce[i]:ce[i + 1]], used[ce[i]:ce[i + 1]], bgd, M, offset, out_shape,
                                      r0, r1, f1, width, tuple(ks))
             for i, b in enumerate(data.to_delayed().ravel())]
    tot = {k: {} for k in ks}; left = {k: 0 for k in ks}

    def _add(res):
        for k, (acc, lf) in res.items():
            left[k] += lf
            for b, a in acc.items():
                if b in tot[k]:
                    t = tot[k][b]; t[0] += a[0]; t[1] += a[1]; t[2] += a[2]; t[3] += a[3]
                else:
                    tot[k][b] = a
    if verbose:
        print(f'run {run}: one pass over {len(tid)} shots, fringe visibility of {region} (f1 {f1:g}, width {width:g}, '
              f'k {tuple(ks)}; first time, then cached)', flush=True)
    try:
        from dask.distributed import default_client, as_completed
        client = default_client()
        for f, res in as_completed(client.compute(tasks), with_results=True):
            _add(res); f.release()
    except (ImportError, ValueError):
        for res in dask.compute(*tasks):
            _add(res)
    out = dict(px=np.arange(x0, x1), n_used=int(used.sum()), f1=f1, width=width)
    for k in ks:
        bins = np.array(sorted(tot[k]), int)
        out[f'k{k}_p'] = bins * fine
        out[f'k{k}_S0'] = np.array([tot[k][b][0] for b in bins])
        out[f'k{k}_S1'] = np.array([tot[k][b][1] for b in bins])
        out[f'k{k}_A1'] = np.array([tot[k][b][2] for b in bins])
        out[f'k{k}_n'] = np.array([tot[k][b][3] for b in bins])
        out[f'k{k}_left'] = left[k]
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f'sums.tmp{os.getpid()}.npz'
    np.savez_compressed(tmp, **out); os.replace(tmp, d / 'sums.npz')
    (d / 'meta.json').write_text(json.dumps(dict(run=int(run), region=region, f1=f1, width=width, ks=list(ks),
                                                 chunk=chunk, fine=fine, skip=skip, angle=setup['angle'],
                                                 dark=setup['dark'], n_used=int(used.sum()),
                                                 left={str(k): left[k] for k in ks}), indent=1))
    if verbose:
        print(f'run {run}: {int(used.sum())} used shots, {len(out["k1_p"]) if 1 in ks else "-"} bins, left over per k '
              f'{[left[k] for k in ks]}  [{time.time() - t0:.0f} s] -> {d.name}', flush=True)
