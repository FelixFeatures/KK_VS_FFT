"""Check of the 'Series' section of 01 (08.12.): runs the setup, run-table and quick-look cells of the CURRENT
01_loading_and_calibration.ipynb (not the submit cell); figure -> db/plots/series_check/<time>.png. Run:
    python tools/vsbridge.py run 1_KK_analysis/tests/nb01_series_check.py --kernel flash --timeout 3600
"""
import json, os, time
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython import get_ipython
out = f'{P}/db/plots/series_check'
os.makedirs(out, exist_ok=True)
stamp = time.strftime('%Y-%m-%d_%H%M%S')
plt.show = lambda *a, **k: [plt.figure(n).savefig(f'{out}/{stamp}_{i}.png', dpi=80) for i, n in enumerate(plt.get_fignums())] and plt.close('all')
nb = json.load(open(f'{P}/1_KK_analysis/01_loading_and_calibration.ipynb'))
src = {c.get('id'): ''.join(c['source']) for c in nb['cells']}
sh = get_ipython()
for cid in ('c01', 'c03', 'ser_quick'):
    print(f'---- {cid}', flush=True)
    r = sh.run_cell(src[cid], store_history=True)
    if not r.success:
        raise SystemExit(f'FAILED in {cid}')
print('done', out, stamp, flush=True)
