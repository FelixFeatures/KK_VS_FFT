"""Run selected cells of the CURRENT 01_loading_and_calibration.ipynb unchanged in a fresh kernel on jhub (08.12.);
the cell ids are listed in tests/nb01_run_cells.json; figures -> db/plots/nb01_run/<time>/<nn>_<id>.png. Run:
    python tools/vsbridge.py run 1_KK_analysis/tests/nb01_run.py --kernel flash --timeout 5400
"""
import json, os, time
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython import get_ipython
out = f'{P}/db/plots/nb01_run/{time.strftime("%Y-%m-%d_%H%M%S")}'
os.makedirs(out, exist_ok=True)
cur = {'n': 0, 'id': ''}


def show(*a, **k):
    for num in plt.get_fignums():
        cur['n'] += 1
        plt.figure(num).savefig(f'{out}/{cur["n"]:02d}_{cur["id"]}.png', dpi=80, bbox_inches='tight')
    plt.close('all')


plt.show = show
nb = json.load(open(f'{P}/1_KK_analysis/01_loading_and_calibration.ipynb'))
src = {c.get('id'): ''.join(c['source']) for c in nb['cells']}
ids = json.load(open(f'{P}/1_KK_analysis/tests/nb01_run_cells.json'))
sh = get_ipython()
t0 = time.time()
for cid in ids:
    cur['id'] = cid
    print(f'---- {cid}  [{time.time() - t0:.0f} s]', flush=True)
    r = sh.run_cell(src[cid], store_history=True)
    show()
    if not r.success:
        print(f'FAILED in {cid}', flush=True)
        break
print(f'done after {time.time() - t0:.0f} s, figures in {out}', flush=True)
