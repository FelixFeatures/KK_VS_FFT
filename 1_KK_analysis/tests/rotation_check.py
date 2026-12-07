"""Check marana.straighten (shear / rotate): synthetic tilted line, count conservation, timing on real shots."""
import os, sys, time
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis')
sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import numpy as np, xarray as xr
import marana

# synthetic: a line of constant "energy" tilted by 2 deg, Gaussian width 3 px along dim_1
n = 512
A = 2.0
y, x = np.mgrid[0:n, 0:n].astype(float)
c = (n - 1) / 2
line = np.exp(-0.5 * ((y - (200 + np.tan(np.deg2rad(A)) * (x - c))) / 3) ** 2).astype('float32')
da = xr.DataArray(np.stack([line, 2 * line]), dims=('train_id', *marana.DIMS),
                  coords={marana.DIMS[0]: np.arange(n), marana.DIMS[1]: np.arange(n)}).chunk({'train_id': 1})
for mode in ['shear', 'rotate']:
    out = marana.straighten(da, A, mode=mode).compute()
    f = out[0].values
    cols = slice(50, n - 50)
    pk = np.nanargmax(f[:, cols], axis=0)
    prof = np.nanmean(f[:, cols], axis=1)
    fw = (prof > prof.max() / 2).sum()
    print(f'{mode:6s} peak row min/max over columns {pk.min()}/{pk.max()} (raw: '
          f'{np.argmax(line[:, cols], 0).min()}/{np.argmax(line[:, cols], 0).max()}),  '
          f'FWHM of column-mean {fw} px (raw single col {(line[:, 256] > 0.5).sum()}),  '
          f'sum ratio {np.nansum(f[:, cols]) / line[:, cols].sum():.4f}, min {np.nanmin(f):.3g}, '
          f'NaN px {np.isnan(f).sum()}, shot2/shot1 {np.nansum(out[1].values) / np.nansum(f):.3f}')
print('sign check: wrong-sign shear peak spread', np.ptp(np.nanargmax(
    marana.straighten(da, -A, mode='shear')[0].values[:, 50:-50], axis=0)))

# real: timing on 58298 shots, dark 58313
from fab.magic import config, beamtime, fl26tas  # noqa
raw = fl26tas.marana.load(daq_run=58298)
print('raw chunks', raw.chunks[0][:3], raw.chunks[1], raw.chunks[2])
bg = marana.mean_frame(58313)
sig = raw.isel(train_id=slice(0, 490)).astype('float32') - bg
for mode in ['shear', 'rotate']:
    t = time.time()
    s = marana.straighten(sig, 1.0, mode=mode).sum('train_id').compute()
    print(f'{mode}: 490 shots in {time.time() - t:.1f} s, dims {s.dims}, attrs {s.attrs}')
