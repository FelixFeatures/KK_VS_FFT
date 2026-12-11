"""KK cell of 02 for several region sets, raw and NORM_REF (08.12.), + a diagnostic of the 0 mbar mismatch.

Runs the cells 1, 2, 3, 12 of the CURRENT 02_analysis.ipynb unchanged (full-data mode AN_FULL=1: all shots, pool runs,
nothing published), then cell 13 once per configuration with only KK_OD_REGIONS / NORM_REF replaced. Region 'full' =
all rows of the ROI as ONE region (added to KK_SETUP['regions'] for this script only). Rows sorted by pressure (cell 12).
Last figure: mismatch diagnostic from the same caches (no new reads).
Figures -> db/plots/kk_region_sets/<time>/<name>.png. Run:
    python tools/vsbridge.py run 1_KK_analysis/tests/kk_region_sets.py --kernel flash --timeout 3600
"""
import json
import os
import re
import time

os.environ['AN_FULL'] = '1'
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython import get_ipython

out = f'{P}/db/plots/kk_region_sets/{time.strftime("%Y-%m-%d_%H%M%S")}'
os.makedirs(out, exist_ok=True)
name = {'v': 'setup'}


def show(*a, **k):
    for i, num in enumerate(plt.get_fignums()):
        plt.figure(num).savefig(f'{out}/{name["v"]}{"_" + str(i) if i else ""}.png', dpi=90, bbox_inches='tight')
    plt.close('all')


plt.show = show
nb = json.load(open(f'{P}/1_KK_analysis/02_analysis.ipynb'))
src = {i: ''.join(c['source']) for i, c in enumerate(nb['cells'])}

IDX = {c.get('id'): i for i, c in enumerate(nb['cells'])}          # cells by id (indices shift when cells are added)
sh = get_ipython()


def run(code, label):
    name['v'] = label
    print(f'---- {label}', flush=True)
    r = sh.run_cell(code, store_history=True)
    show()
    if not r.success:
        raise SystemExit(f'FAILED in {label}')


for i, label in ((IDX['c01'], 'cell01'), (IDX['c98e5cde'], 'cell02_overview'), (IDX['2464ab70'], 'cell03'),
                 (IDX['kk_sel'], 'cell12_histograms')):
    run(src[i], label)
run("r = KK_SETUP['roi']['marana_dim_1']\n"
    "KK_SETUP = dict(KK_SETUP, regions=dict(KK_SETUP['regions'], full=slice(r.start, r.stop)))\n"
    "print('regions', KK_SETUP['regions'])", 'add_full')

CONFIGS = [('full', ['full']), ('signal_between', ['signal', 'between']), ('between', ['between'])]
_jobs = [(t_, r_, n_) for t_, r_ in CONFIGS for n_ in (False, True)]   # names unused by the notebook cells
for _tag, _regs, _norm in _jobs:
    _c = re.sub(r'KK_OD_REGIONS = \[.*?\]([^\n]*)', f'KK_OD_REGIONS = {_regs!r}\\1', src[IDX['kk_od']], count=1, flags=re.S)
    _c = re.sub(r'^NORM_REF = \w+', f'NORM_REF = {_norm}', _c, count=1, flags=re.M)
    assert f'KK_OD_REGIONS = {_regs!r}' in _c and f'NORM_REF = {_norm}' in _c
    run(_c, f'kk_{_tag}_{"normref" if _norm else "raw"}')

DIAG = r'''
# 0 mbar mismatch: statistics or spectrum? Reference lobe only (never sees the gas), mean per shot.
rr = KK_SETUP['regions']['reference']
E = ec.energy(CAL, kk_sums[58405].marana_dim_2.values)
def spec(r, blocks=None):
    S, n = ec.select_sums(kk_sums[r], None, blocks)
    return S.sel(marana_dim_1=slice(rr.start, rr.stop - 1)).values.sum(0) / n, n
gas = [g for g, _ in KK_PAIRS]
fig, ax = plt.subplots(1, 3, figsize=(20, 5), layout='constrained')
for g in gas:
    s, n = spec(g)
    ax[0].plot(E, s / s.max(), lw=0.8, label=f'{g} ({kk_sums[g].mbar:.0f} mbar, {n} shots)')
s0, n0 = spec(58405)
ax[0].plot(E, s0 / s0.max(), 'k', lw=2, label=f'58405 (0 mbar, {n0} shots)')
ax[0].set(title='reference lobe: mean spectrum per shot / max', xlim=(22.4, 23.7), xlabel='photon energy (eV)')
ax[0].legend(fontsize=7)
with np.errstate(divide='ignore', invalid='ignore'):
    for r, c in ((58405, 'k'), (58404, 'C0'), (58403, 'C1')):
        a, na = spec(r, [0, 1]); b, nb_ = spec(r, [2, 3])
        ax[1].plot(E, -np.log(a / b), color=c, lw=1, label=f'{r}: 1st half / 2nd half ({na} / {nb_} shots)')
    for g, c in ((58404, 'C0'), (58403, 'C1')):
        ax[1].plot(E, -np.log(spec(g)[0] / s0), color=c, lw=2, ls='--', label=f'{g} / 58405')
ax[1].axhline(0, color='grey', lw=0.5)
ax[1].set(title='"OD" of the reference lobe: same run split in halves (noise) vs gas / 0 mbar',
          xlim=(22.4, 23.7), ylim=(-1, 1), xlabel='photon energy (eV)', ylabel='-ln ratio')
ax[1].legend(fontsize=7)
for g in gas + [58405]:
    cs = [float(np.sum(E * spec(g, [b])[0]) / np.sum(spec(g, [b])[0])) for b in range(N_BLOCKS)]
    ax[2].plot(np.arange(N_BLOCKS) + 0.05 * (g % 20), cs, 'o-', ms=4, color='k' if g == 58405 else None,
               lw=2 if g == 58405 else 0.8, label=f'{g}')
ax[2].set(title='centroid of the reference spectrum per shot block (time order in the run)',
          xlabel='block (quarter of the run)', ylabel='centroid (eV)')
ax[2].legend(fontsize=7)
plt.show()
for g in gas + [58405]:
    s, n = spec(g)
    print(f'{g}: {kk_sums[g].mbar:6.1f} mbar  centroid {np.sum(E * s) / np.sum(s):.4f} eV  '
          f'rms width {np.sqrt(np.sum((E - np.sum(E * s) / np.sum(s))**2 * s) / np.sum(s)) * 1e3:.0f} meV  {n} shots')
'''
run(DIAG, 'mismatch_0mbar')
print(f'done, figures in {out}', flush=True)
