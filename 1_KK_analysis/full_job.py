"""Full-data job of 02_analysis.ipynb (submitted by analysis.schedule() on SLURM, partition upex, one node).

Reruns the cells the notebook published (db/analysis/state.json: code as last run + settings) in notebook order
with ALL shots (AN_FULL=1: no chunks, the pool runs added), which fills the caches, and saves every figure to
db/plots/analysis/<YYYY-mm-dd_HHMMSS>/<nn>_<cell>.png. Result: db/analysis/job_done.json.
Argument: the state signature it was submitted for (the job stops if the settings changed meanwhile).
"""
import os
import sys
import time

os.environ['AN_FULL'] = '1'
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'

SETUP = """
import os, sys
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis')
import numpy as np
import matplotlib.pyplot as plt
import dask
from fab.magic import config, beamtime, fl26tas
import runtable, background, marana
import analysis as an
CMAP = 'nipy_spectral'
HC = 1239.84198
"""

if __name__ == '__main__':                       # guard: dask spawns its worker processes
    os.chdir(P + '/1_KK_analysis')
    sys.path.insert(0, P + '/common')
    sys.path.insert(0, P + '/1_KK_analysis/packages')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from IPython.core.interactiveshell import InteractiveShell
    import analysis as an

    want = sys.argv[1] if len(sys.argv) > 1 else None
    st = an.read_state()
    sig = an.state_sig(st)
    jid = os.environ.get('SLURM_JOB_ID')
    if want and sig != want:
        print(f'settings changed since submission ({want} -> {sig}): nothing to do', flush=True)
        sys.exit(0)
    session = time.strftime('%Y-%m-%d_%H%M%S')
    out = an.paths.DB / 'plots' / 'analysis' / session
    out.mkdir(parents=True, exist_ok=True)
    cur = {'sec': 'setup', 'n': 0}
    _savefig = plt.savefig

    def show(*a, **k):
        for num in plt.get_fignums():
            cur['n'] += 1
            plt.figure(num).savefig(out / f'{cur["n"]:02d}_{cur["sec"]}.png', dpi=110, bbox_inches='tight')
        plt.close('all')

    plt.show = show
    plt.savefig = lambda name, *a, **k: _savefig(out / os.path.basename(str(name)), *a, **k)   # cells' own files

    sh = InteractiveShell.instance()
    t0 = time.time()
    ok, failed = True, None
    for sec in ('setup',) + an.SECTIONS:
        src = SETUP if sec == 'setup' else st.get('cells', {}).get(sec)
        if not src:
            continue
        cur['sec'] = sec
        print(f'---- {sec}  [{time.time() - t0:.0f} s]', flush=True)
        r = sh.run_cell(src, store_history=False)
        show()
        if not r.success:
            ok, failed = False, sec
            break
    ns = sh.user_ns
    an._write_json(an.DONE, dict(id=jid, sig=sig, ok=ok, section=failed, finished=time.time(),
                                 runs=[int(r) for r in ns.get('RUNS', [])], plots=str(out.relative_to(an.paths.PROJECT)),
                                 seconds=round(time.time() - t0)))
    print(f'{"done" if ok else "FAILED in " + failed} after {time.time() - t0:.0f} s, plots in {out}', flush=True)
