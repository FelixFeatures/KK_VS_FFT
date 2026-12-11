"""Test of a queued 02 cell (plot_queue/NN_*.py, 10.12.2026): runs the cells CELLS (default c01, c98e5cde, 2464ab70, kk_sel, kk_od) of the
CURRENT 02_analysis.ipynb unchanged (AN_FULL=1: all shots, nothing published), then the queued cells QUEUE (both set in the first lines of the run). Figures ->
db/plots/queue_check/<time>/. Run:
    python tools/vsbridge.py run 1_KK_analysis/tests/queue_cell_check.py --kernel flash --timeout 3600 \
        --push 1_KK_analysis/plot_queue/01_kk_phase_vs_pressure.py
"""
import json, os, time
os.environ['AN_FULL'] = '1'
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
QUEUE = os.environ.get('QUEUE', '01_kk_phase_vs_pressure.py').split(',')
CELLS = os.environ.get('CELLS', 'c01,c98e5cde,2464ab70,kk_sel,kk_od').split(',')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython import get_ipython

out = f'{P}/db/plots/queue_check/{time.strftime("%Y-%m-%d_%H%M%S")}'
os.makedirs(out, exist_ok=True)
name = {'v': 'setup'}


_count = {}


def show(*a, **k):
    for num in plt.get_fignums():
        i = _count.get(name['v'], 0); _count[name['v']] = i + 1   # several plt.show() in one cell: _1, _2, ...
        plt.figure(num).savefig(f'{out}/{name["v"]}{"_" + str(i) if i else ""}.png', dpi=90, bbox_inches='tight')
    plt.close('all')


plt.show = show
nb = json.load(open(f'{P}/1_KK_analysis/02_analysis.ipynb'))
cells = {c.get('id'): ''.join(c['source']) for c in nb['cells']}
sh = get_ipython()


def run(code, label):
    name['v'] = label
    print(f'---- {label}', flush=True)
    r = sh.run_cell(code, store_history=True)
    show()
    if not r.success:
        raise SystemExit(f'FAILED in {label}')


for cid in CELLS:
    run(cells[cid], cid)
for q in QUEUE:                       # 'cell:<id>' = a cell of 02 (unchanged), else a plot_queue file
    if q.startswith('cell:'):
        run(cells[q[5:]], q[5:])
    else:
        run(open(f'{P}/1_KK_analysis/plot_queue/{q}').read(), q.replace('.py', ''))
print(f'done, figures in {out}', flush=True)
