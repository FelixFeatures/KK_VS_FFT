"""Redraw all figures of 02_analysis.ipynb on jhub (new script, 08.12.): every code cell of the CURRENT notebook in a
fresh kernel, full-data mode (AN_FULL=1: all shots, pool runs added, nothing published / no SLURM job), figures to
db/plots/nb02_redraw/<YYYY-mm-dd_HHMMSS>/<nn>_cell<k>.png. Run:
    python tools/vsbridge.py run 1_KK_analysis/tests/nb02_redraw.py --kernel flash --timeout 5400
"""
import json
import os
import time

os.environ['AN_FULL'] = '1'
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython import get_ipython

out = f'{P}/db/plots/nb02_redraw/{time.strftime("%Y-%m-%d_%H%M%S")}'
os.makedirs(out, exist_ok=True)
cur = {'cell': 0, 'n': 0}
_savefig = plt.savefig


def show(*a, **k):
    for num in plt.get_fignums():
        cur['n'] += 1
        plt.figure(num).savefig(f'{out}/{cur["n"]:02d}_cell{cur["cell"]:02d}.png', dpi=100, bbox_inches='tight')
    plt.close('all')


plt.show = show
plt.savefig = lambda name, *a, **k: _savefig(f'{out}/{os.path.basename(str(name))}', *a, **k)

nb = json.load(open(f'{P}/1_KK_analysis/02_analysis.ipynb'))
sh = get_ipython()
t0 = time.time()
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    if c['cell_type'] != 'code' or not src.strip():
        continue
    cur['cell'] = i
    print(f'---- cell {i}  [{time.time() - t0:.0f} s]', flush=True)
    r = sh.run_cell(src, store_history=True)
    show()
    if not r.success:
        print(f'FAILED in cell {i}', flush=True)
        break
print(f'done after {time.time() - t0:.0f} s, figures in {out}', flush=True)
