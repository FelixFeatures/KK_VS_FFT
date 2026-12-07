"""Which dark run matches scan 58298? Compare signal-free pixels of the 58298 mean with candidate dark runs."""
import os, sys, re
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis'); sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import numpy as np, h5py
import paths, background
RUN = 58298
# Marana settings in the raw files
def settings(run):
    f = paths.run_files(run)[0]; out = {}
    with h5py.File(f) as h:
        ks = []; h.visititems(lambda n, o: ks.append(n) if isinstance(o, h5py.Dataset) and re.search('MARANA', n, re.I) and n.endswith('value') else None)
        for k in ks:
            d = h[k]
            if d.ndim <= 1 and d.size < 5000:
                v = d[()]; out[k.split('MARANAX')[-1] or k] = np.round(np.nanmean(v.astype(float)), 4) if v.dtype.kind in 'fiu' else v[:1]
            else: out[k.split('MARANAX')[-1] or k] = f'shape {d.shape}'
    return out
s0 = settings(RUN); print('Marana channels in', RUN, ':'); [print('  ', k, v) for k, v in s0.items()]
cands = [58278, 58313, 58412, 58038, 58173]
for c in cands:
    sc = settings(c); diff = {k: (s0.get(k), sc.get(k)) for k in set(s0) | set(sc) if str(s0.get(k)) != str(sc.get(k))}
    print(c, 'settings differing from', RUN, ':', diff)
sig = background.load(RUN, cache=True).values          # mean of the scan itself (cached, ~1 min first time)
mask = np.ones(sig.shape, bool); mask[400:1600, 300:1200] = False   # signal-free region
print(f'{RUN} mean frame, signal-free region: mean {sig[mask].mean():.3f}')
for c in cands:
    d = background.load(c).values
    r = (sig - d)[mask]
    # fixed-pattern match: correlation of pixel deviations from their row/col smooth level
    a = sig[mask] - sig[mask].mean(); b = d[mask] - d[mask].mean()
    print(f'dark {c}: mean {d[mask].mean():.3f} | residual mean {r.mean():+.3f} std {r.std():.3f} | '
          f'pixel corr {np.corrcoef(a, b)[0,1]:.3f} | dark min/max {d.min():.0f}/{d.max():.0f}')
