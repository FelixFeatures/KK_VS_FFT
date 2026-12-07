"""How does FAB compute on jhub? scheduler, workers, throughput of a full-run Marana mean."""
import os, sys, time, inspect
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis'); sys.path.insert(0, P + '/common')
import dask, numpy as np
from fab.magic import config, beamtime, fl26tas
import fab.maxwell as mx
print([n for n in dir(mx) if not n.startswith('_')])
print(inspect.getsource(mx)[:3000])
from dask.distributed import default_client
c = default_client(); print(c); print('dashboard', c.dashboard_link)
print('workers', {k: (v['nthreads'], round(v['memory_limit']/1e9, 1)) for k, v in c.scheduler_info()['workers'].items()})
print('cpus', os.cpu_count(), 'mem GB', round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9))
m = fl26tas.marana.load(daq_run=58298)
print('chunks', m.chunks[0][:3], 'n chunks', len(m.chunks[0]), 'GB', m.nbytes / 1e9)
t = time.time(); a = m.astype('float64').mean('train_id').compute(); dt = time.time() - t
print(f'full mean float64: {dt:.1f}s, {m.nbytes/1e9/dt:.2f} GB/s')
t = time.time(); b = m.sum('train_id', dtype='uint64').compute(); dt = time.time() - t
print(f'full sum uint64: {dt:.1f}s, {m.nbytes/1e9/dt:.2f} GB/s, equal {np.allclose(a.values, b.values / m.sizes["train_id"])}')
