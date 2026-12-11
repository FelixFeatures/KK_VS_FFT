"""Build 1_KK_analysis/03_simulation.ipynb from 02_analysis.ipynb: the same workflow on simulated data.

    python tools/build_03_simulation.py            # writes 03_simulation.ipynb (outputs empty)

What changes against 02 (everything else is copied cell by cell, unchanged):
  - title cell: what the notebook is;
  - setup cell: runs on jhub (GPFS) and locally; `ec` / `an` are the stand-ins sim_ec / sim_an (packages/), so the
    cells of 02 run unchanged on simulated runs (no caches, no background worker, no real run touched);
  - loading cell (the first `SETTINGS = ...` cell of 02): the simulation parameters on top (SIM, MATCH), then 02's
    settings with the simulated runs (9004xx = 584xx);
  - appended: truth vs retrieved (the simulation knows OD and phase).
Rerun after every change of 02 to keep 03 in step: cells are matched by position, and the setup / loading cells are
found by their content (`%load_ext autoreload`, `SETTINGS =`).
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / '1_KK_analysis'
SRC, DST = ROOT / '02_analysis.ipynb', ROOT / '03_simulation.ipynb'

TITLE = """# 03 Simulation: the workflow of 02 on simulated data

Same cells as `02_analysis.ipynb`, on **simulated** runs: the parameters cell (next but one) sets the world the data
come from (`SIM`, all parameters documented in `packages/simulation.py`); `MATCH` takes lobe shapes, spectrum, line,
pressure, pulse energies and fringes from real runs (jhub only). Simulated runs have their own numbers
(9004xx = the real 584xx); `ec` and `an` are the stand-ins `sim_ec` / `sim_an` (no caches, no worker, no real run
touched). The last section compares what the analysis retrieves with the truth.

Built by `tools/build_03_simulation.py` from 02: change 02, then rebuild (edits made only here are overwritten).
"""

SETUP = """# packages/*.py are re-imported when changed: no kernel restart
%load_ext autoreload
%autoreload 2
import os, sys
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
if os.path.isdir(P):                         # jhub
    os.chdir(P + '/1_KK_analysis'); BASE = P
else:                                        # locally: the notebook folder is 1_KK_analysis
    BASE = os.path.abspath('..')
sys.path.insert(0, BASE + '/common')
sys.path.insert(0, BASE + '/1_KK_analysis/packages')

import numpy as np
import matplotlib.pyplot as plt
import dask
try:
    from fab.magic import config, beamtime, fl26tas   # jhub: dask cluster; real runs for sim.match
except ImportError:
    print('no FAB: simulation only (MATCH needs jhub)')

import marana          # packages/marana.py (check_regions, ...)
import simulation as sim   # packages/simulation.py: the simulated world (parameters, frames, truth)
import sim_ec as ec    # stand-in for energy_cal: load_run / plot_run / intensity_sums of simulated runs
import sim_an as an    # stand-in for analysis: same functions, no caches, no background worker

CMAP = 'nipy_spectral'
HC = 1239.84198        # eV nm
"""

SIM_BLOCK = """import importlib
importlib.reload(sim); importlib.reload(marana); importlib.reload(ec); importlib.reload(an)

# ===================== simulation: the world the data come from (all parameters: packages/simulation.py) =====
SIM = sim.defaults()             # Sunday series, 24.4 eV nominal, filter F5, geometry and calibration of plan1
SIM.update(
    N_SHOTS=300,                 # shots per run (real: ~9900; time and memory grow with it)
    SEED=1,                      # same seed -> same data
    # FEL (SASE): centre, FWHM, spike width (None: smooth), pulse energy (gamma: mean, shape)
    E0=23.135, BW=0.13, SPIKE=0.03, GMD_MEAN=4.0, GMD_K=4.0,
    # gas, proportional to the pressure: 1s3p (centre, width, integral of OD per mbar) + broadband OD per mbar;
    # REDIR: amplitude of the line light redirected into a broad profile (reaches the gap)
    E_LINE=23.08702, GAMMA=0.020, S_PER_MBAR=2.2e-4, OD_BB_PER_MBAR=5.5e-3, REDIR=0.0,
    # fringes where both arms overlap: frequency along marana_dim_1, delay of the reference arm (tilt),
    # piston per shot (rad rms; None: uniform random), higher orders of the cross term
    F1=0.18, TAU=-30.0, PIST_RAD=0.5, HARMONICS=(0.3, 0.15),
    # detector: resolution along marana_dim_2 (px rms), read noise (counts), counts per photon
    RES_PX=1.5, READ_NOISE=3.0, GAIN=1.0,
)
MATCH = None                     # e.g. dict(gas=58402, vac=58405, settings='plan1'): lobe shapes, spectrum, line,
                                 # pressure, pulse energies and fringes from these real runs (jhub, cached means)
if MATCH:
    SIM = sim.match(SIM, **MATCH)
sim.configure(SIM)
# ===================== from here as in 02_analysis, on the simulated runs (9004xx = 584xx) ========================
"""

TRUTH_MD = """## Simulation: truth vs retrieved

The simulation knows the response of the sample arm: `sim.truth(run, E)` gives OD and phase (`Im ln t`, > 0 below
the line) and `OD_inst`, the OD a ratio of mean spectra shows after the instrument. Compared with the KK cell (OD
and KK phase, rows pooled) and with the phase retrieval (sideband phase gas - 0 mbar, rows pooled). Constant and
slope of the phases are removed before comparing (KK and the piston cannot fix them). The `between` region mixes
both arms, so its OD is smaller than the sample arm's.
"""

TRUTH = """importlib.reload(sim)

def detrend(E, y):
    \"\"\"y minus its straight-line fit over E (NaN ignored).\"\"\"
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return y
    return y - np.polyval(np.polyfit(E[ok], y[ok], 1), E)


gas_runs = list(dict.fromkeys(g for g, _ in kk))
fig, axs = plt.subplots(len(gas_runs), 2, figsize=(15, 3.4 * len(gas_runs)), squeeze=False, layout='constrained',
                        sharex=True)
for g, (a0, a1) in zip(gas_runs, axs):
    for region in KK_OD_REGIONS:
        d = kk[g, region]; E = d['E']; t = sim.truth(g, E=E)
        a0.plot(E, d['OD_pool'], label=f'KK cell OD ({region})')
        a1.plot(E, detrend(E, d['phi_pool']), label=f'KK phase ({region})')
    a0.plot(E, t['OD_inst'], 'k--', lw=1, label='truth: OD after instrument (sample arm)')
    a0.plot(E, t['OD'], 'k:', lw=0.8, label='truth: OD (sample arm)')
    a1.plot(E, detrend(E, t['phase']), 'k--', lw=1, label='truth: phase (sample arm)')
    v = kk[g, KK_OD_REGIONS[0]]['vac']
    if 'ph_res' in globals() and g in ph_res and v in ph_res:      # phase retrieval: gas - 0 mbar, rows pooled
        dg, dv = ph_res[g], ph_res[v]
        xg = dg['c']['photon_energy'].values if 'photon_energy' in dg['c'].coords else dg['c'][dg['c'].dims[1]].values
        dphi = np.angle(dg['pool'] * np.conj(dv['pool']))
        a1.plot(xg, detrend(xg, np.unwrap(np.where(np.isfinite(dphi), dphi, 0))), color='C3', lw=1,
                label=f'retrieved: sideband phase gas - 0 mbar ({dg["region"]})')
    a0.set(ylabel='OD', title=f'{g}: {sim.params()["RUNS"][g]:g} mbar')
    a1.set(ylabel='phase - linear fit (rad)', xlim=(E.min(), E.max()))
    for a in (a0, a1):
        a.axvline(sim.params()['E_LINE'], color='r', ls=':', lw=0.8); a.legend(fontsize=7)
for a in axs[-1]:
    a.set_xlabel('photon energy (eV)')
plt.show()
"""


def src(text):
    lines = text.splitlines(keepends=True)
    return lines


def cell(kind, text):
    c = dict(cell_type=kind, metadata={}, source=src(text))
    if kind == 'code':
        c.update(execution_count=None, outputs=[])
    return c


def main():
    nb = json.loads(SRC.read_text(encoding='utf8'))
    out = []
    i_setup = next(i for i, c in enumerate(nb['cells']) if '%load_ext autoreload' in ''.join(c['source']))
    i_load = next(i for i, c in enumerate(nb['cells']) if re.search(r'^SETTINGS\s*=', ''.join(c['source']), re.M))
    for i, c in enumerate(nb['cells']):
        s = ''.join(c['source'])
        if i == 0 and c['cell_type'] == 'markdown':
            out.append(cell('markdown', TITLE))
        elif i == i_setup:
            out.append(cell('code', SETUP))
        elif i == i_load:
            body = re.sub(r'^import importlib\n', '', s)
            body = re.sub(r'^import energy_cal as ec\n', '', body, flags=re.M)
            body = re.sub(r'^importlib\.reload\(marana\);.*\n', '', body, flags=re.M)
            body = re.sub(r"^SETTINGS = '[^']*'", "SETTINGS = 'simulation'", body, flags=re.M)
            body = re.sub(r"^SERIES = '[^']*'", "SERIES = 'sunday'", body, flags=re.M)   # simulated runs = 1s3p series
            body = re.sub(r'\b584(\d\d)\b', r'9004\1', body)               # real run numbers -> simulated
            body = re.sub(r"^POOL = '[^']*'", 'POOL = []      ', body, flags=re.M)
            body = re.sub(r'^BACKGROUND = True', 'BACKGROUND = False', body, flags=re.M)
            out.append(cell('code', SIM_BLOCK + body))
        else:
            nc = dict(cell_type=c['cell_type'], metadata={}, source=c['source'])
            if c['cell_type'] == 'code':
                nc.update(execution_count=None, outputs=[])
            out.append(nc)
    while out and out[-1]['cell_type'] == 'code' and not ''.join(out[-1]['source']).strip():
        out.pop()                                                      # empty cells at the end of 02
    out += [cell('markdown', TRUTH_MD), cell('code', TRUTH)]
    new = dict(nb, cells=out)
    DST.write_text(json.dumps(new, indent=1, ensure_ascii=False) + '\n', encoding='utf8')
    print(f'{DST.name}: {len(out)} cells from {SRC.name} ({len(nb["cells"])} cells), setup cell {i_setup}, '
          f'loading cell {i_load}')


if __name__ == '__main__':
    sys.exit(main())
