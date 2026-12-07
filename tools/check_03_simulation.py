"""Run every code cell of 1_KK_analysis/03_simulation.ipynb locally (no FAB, Agg backend, few shots) and save figures.

    python tools/check_03_simulation.py [N_SHOTS] [OUT_DIR]      # defaults: 200 shots (02's shot cell picks shot 124), %TEMP%/sim03_check

Prints `cell i ok <s>` per code cell; stops at the first failing cell with its traceback (exit code 1).
Figures (plt.show and the FFT savefig of 02) go to OUT_DIR; the notebook itself is not changed.
"""
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                        # noqa: E402

NB_DIR = Path(__file__).resolve().parents[1] / '1_KK_analysis'
N = sys.argv[1] if len(sys.argv) > 1 else '200'
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else Path(tempfile.gettempdir()) / 'sim03_check')
OUT.mkdir(parents=True, exist_ok=True)
for f in OUT.glob('*.png'):
    f.unlink()
os.chdir(NB_DIR)
nb = json.loads((NB_DIR / '03_simulation.ipynb').read_text(encoding='utf8'))
k = 0


def show(*a, **kw):
    global k
    for n in plt.get_fignums():
        k += 1
        plt.figure(n).savefig(OUT / f'fig{k:02d}.png', dpi=60)
    plt.close('all')


plt.show = show
g = {'__name__': '__main__'}
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code':
        continue
    s = '\n'.join(l for l in ''.join(c['source']).splitlines() if not l.lstrip().startswith('%'))
    s = s.replace('N_SHOTS=300', f'N_SHOTS={N}').replace("plt.savefig(f'", f"plt.savefig(f'{OUT.as_posix()}/")
    t = time.time()
    try:
        exec(compile(s, f'cell{i}', 'exec'), g)
        show()
    except Exception:
        traceback.print_exc()
        print(f'cell {i} FAILED')
        sys.exit(1)
    print(f'cell {i} ok {time.time() - t:.1f} s', flush=True)
print(f'all code cells ok; figures in {OUT}')
