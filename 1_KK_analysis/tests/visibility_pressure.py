"""Fringe visibility per 0.1 mbar pressure bin, single shots and k-shot averages (k = 1..5), 10.12.2026.

Definition (deck slide 13): per energy column E, FFT along the rows y of 'between' (x Hann along y, as in 02):
    c_0(y)   = iFFT[F . W_0],   c_+1(y) = iFFT[F . W_+1] exp(-2 pi i f1 y)
    W_0 / W_+1: Hann windows of width WIDTH around f = 0 / f = F1 (the same F1 for all runs); no window along time.
A "shot" here = the mean frame of k consecutive used shots of one run (k = 1: single shots). Per fine pressure bin
(mean pressure of the group, gauge as measured, 'ffill') the sums over groups and rows:
    S0(E) = sum c_0,   S1(E) = sum c_+1 (complex),   A1(E) = sum |c_+1|   -> V_coh = 2|S1|/S0, V_k = 2 A1/S0.
Same data rules as KK: all shots after SKIP, saturated kept, dark / angle / ROI of the KK setup (plan1, ROI_A).
Groups are formed inside chunks of CH shots (CH multiple of 60); shots left over at a chunk end (< k) are counted.
Output: db/visibility_p/<run>.npz. Run:
    python tools/vsbridge.py run 1_KK_analysis/tests/visibility_pressure.py --kernel flash --timeout 3600
"""
import json
import os
import sys
import time

P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import numpy as np
from fab.magic import config, beamtime, fl26tas   # noqa: F401
import energy_cal as ec
import marana
import pressure as pr

S0_, CAL = ec.load_setup('plan1')
ROI_A = dict(marana_dim_1=slice(1100, 1550), marana_dim_2=slice(650, 1200))
REGIONS_A = dict(signal=slice(1100, 1360), between=slice(1360, 1460), reference=slice(1500, 1550))
SETUP = ec.make_setup(S0_['angle'], S0_['dark'], ec._roi_px(ROI_A, CAL), REGIONS_A, name='plan1')
RUNS = [58405, 58404, 58403, 58400, 58401, 58402, 58414, 58415]
REGION = 'between'
F1, WIDTH = 0.18, 0.06
KS = (1, 2, 3, 4, 5)
CH = 600
FINE = 0.1
OUT = f'{P}/db/visibility_p'
os.makedirs(OUT, exist_ok=True)


def _vis_block(block, pid, used, bg, M, offset, out_shape, r0, r1, f1, width, ks):
    """Worker: rotate each used shot, cut the region rows; per k: mean of k consecutive used shots -> FFT along y
    (Hann) -> c_0, c_+1 summed over y -> sums per fine pressure bin (bin of the group mean pressure index)."""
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
        left = len(idx) - ng * k
        acc = {}
        for g in range(ng):
            fr_ = frames[g * k:(g + 1) * k].mean(0)
            F = np.fft.fft(fr_ * hy, axis=0)
            c0 = np.real(np.fft.ifft(F * W0[:, None], axis=0)).sum(0)
            c1 = (np.fft.ifft(F * W1[:, None], axis=0) * demod).sum(0)
            b = int(np.floor(np.mean(pid[idx[g * k:(g + 1) * k]])))   # same bins as pressure.py
            if b not in acc:
                acc[b] = [np.zeros(out_shape[1]), np.zeros(out_shape[1], complex), np.zeros(out_shape[1]), 0]
            a = acc[b]
            a[0] += c0; a[1] += c1; a[2] += np.abs(c1); a[3] += 1
        res[k] = (acc, left)
    return res


def run_one(run):
    import dask
    import cloudpickle
    t0 = time.time()
    raw = ec._fab().marana.load(daq_run=int(run))
    n1, n2 = raw.sizes['marana_dim_1'], raw.sizes['marana_dim_2']
    roi = SETUP['roi']
    win = marana.raw_window(roi, SETUP['angle'], (n1, n2))
    (y0, y1), (x0, x1) = roi['marana_dim_1'].indices(n1)[:2], roi['marana_dim_2'].indices(n2)[:2]
    M = marana._rot_matrix(SETUP['angle'])
    c = np.array([(n1 - 1) / 2, (n2 - 1) / 2])
    offset = M @ (np.array([y0, x0]) - c) + c - np.array([win['marana_dim_1'].start, win['marana_dim_2'].start])
    out_shape = (y1 - y0, x1 - x0)
    rs = SETUP['regions'][REGION]
    r0, r1 = rs.start - y0, rs.stop - y0
    bg = np.asarray(marana.mean_frame(SETUP['dark']), 'float32')[win['marana_dim_1'], win['marana_dim_2']]
    sub = raw.isel(**win).transpose('train_id', 'marana_dim_1', 'marana_dim_2')
    tid = sub.train_id.values
    p = pr.shot_pressure(run, tid, 'ffill', None)
    pos, _, _ = ec.steps(ec.train_info(run, tid)['E_nominal'])
    used = (pos >= ec.SKIP) & np.isfinite(p)
    pidx = np.where(used, p / FINE, np.nan)                          # pressure in units of FINE; group -> round(mean)
    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    data = sub.data.rechunk({0: CH, 1: -1, 2: -1})
    ce = np.r_[0, np.cumsum(data.chunks[0])]
    bgd = dask.delayed(bg, pure=True)
    tasks = [dask.delayed(_vis_block)(b, np.nan_to_num(pidx[ce[i]:ce[i + 1]]), used[ce[i]:ce[i + 1]], bgd, M, offset,
                                      out_shape, r0, r1, F1, WIDTH, KS)
             for i, b in enumerate(data.to_delayed().ravel())]
    tot = {k: {} for k in KS}; left = {k: 0 for k in KS}
    def _add(res):
        for k, (acc, lf) in res.items():
            left[k] += lf
            for b, a in acc.items():
                if b in tot[k]:
                    t = tot[k][b]; t[0] += a[0]; t[1] += a[1]; t[2] += a[2]; t[3] += a[3]
                else:
                    tot[k][b] = a
    try:
        from dask.distributed import default_client, as_completed
        client = default_client()
        for f, res in as_completed(client.compute(tasks), with_results=True):
            _add(res); f.release()
    except (ImportError, ValueError):
        for res in dask.compute(*tasks):
            _add(res)
    out = dict(E=ec.energy(CAL, np.arange(x0, x1)), n_used=int(used.sum()), F1=F1, WIDTH=WIDTH)
    for k in KS:
        bins = np.array(sorted(tot[k]))
        out[f'k{k}_p'] = bins * FINE
        out[f'k{k}_S0'] = np.array([tot[k][b][0] for b in bins])
        out[f'k{k}_S1'] = np.array([tot[k][b][1] for b in bins])
        out[f'k{k}_A1'] = np.array([tot[k][b][2] for b in bins])
        out[f'k{k}_n'] = np.array([tot[k][b][3] for b in bins])
        out[f'k{k}_left'] = left[k]
    np.savez_compressed(f'{OUT}/{run}.npz', **out)
    print(f'{run}: {int(used.sum())} used shots, bins k1 {len(out["k1_p"])}, left over per k '
          f'{[left[k] for k in KS]}  [{time.time() - t0:.0f} s]', flush=True)


for r in (os.environ.get('VRUNS') and [int(x) for x in os.environ['VRUNS'].split(',')]) or RUNS:
    run_one(r)
print('done ->', OUT, flush=True)
