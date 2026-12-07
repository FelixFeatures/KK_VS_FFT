"""Can dask.distributed.progress be used in the flash kernel? (ipywidgets, tqdm, dashboard proxy)"""
import importlib, os
for m in ('ipywidgets', 'tqdm', 'jupyter_server_proxy', 'bokeh'):
    try: mod = importlib.import_module(m); print(m, getattr(mod, '__version__', '?'))
    except Exception as e: print(m, 'MISSING', e)
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis')
from fab.magic import config, beamtime, fl26tas
from dask.distributed import default_client, progress
c = default_client(); print('dashboard', c.dashboard_link, 'JUPYTERHUB_SERVICE_PREFIX', os.environ.get('JUPYTERHUB_SERVICE_PREFIX'))
m = fl26tas.marana.load(daq_run=58313)
f = c.compute(m.sum('train_id', dtype='uint64'))
progress(f, notebook=False)
print('\nresult', float(f.result().mean()))
