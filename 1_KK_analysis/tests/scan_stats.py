"""Statistics per scan step of the Saturday 1s3p scans (58343 2 mbar, 58342 0 mbar ref, 58340 25, 58339 50 mbar).

Per run: Marana trains, undulator SET energy per train (ffill), scan passes (up / down), shots per step and pass,
GMD (hall, pulse resolved, first pulse), pressure, delay motor. Only metadata + train ids: no Marana pixels read.
Writes db/scan_stats/<run>_steps.csv (per step and pass) and prints a summary.
"""
import os, sys
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis')
sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import numpy as np
import pandas as pd
import paths
from fab.magic import config, beamtime, fl26tas  # noqa

HC = 1239.84198
RUNS = [int(a) for a in sys.argv[1:]] or [58343, 58342, 58340, 58339]   # runs from the command line
SKIP = 5                         # shots dropped after each energy change (undulator moving)
OUT = paths.DB / 'scan_stats'
OUT.mkdir(parents=True, exist_ok=True)


def per_train(name, tid):
    """Channel ffilled onto the Marana train ids (1D: first element of extra dims). None if missing."""
    try:
        da = getattr(fl26tas, name).load(daq_run=RUN).compute()
    except Exception as e:                                              # noqa
        print(f'  {name}: {type(e).__name__} {e}'); return None
    for d in [d for d in da.dims if d != 'train_id']:
        da = da.isel({d: 0})
    s = pd.Series(np.asarray(da.values, float), index=da.train_id.values).sort_index()
    s = s[~s.index.duplicated(keep='last')]
    return s.reindex(tid, method='ffill').bfill().values


for RUN in RUNS:
    print(f'\n===== run {RUN}', flush=True)
    m = fl26tas.marana.load(daq_run=RUN)
    tid = m.train_id.values
    dt = np.diff(tid)
    print(f'  marana trains {len(tid)}, train_id {tid[0]}..{tid[-1]} (span {tid[-1] - tid[0]} trains = '
          f'{(tid[-1] - tid[0]) / 10 / 60:.1f} min at 10 Hz), gaps>1: {(dt > 1).sum()}, median step {np.median(dt)}')

    E = np.round(HC / per_train('undulator_wavelength', tid), 2)
    gmd = per_train('gmd_hall_fast', tid)
    mbar = per_train('mbar_target', tid)
    delay = per_train('delay_motor', tid)

    change = np.r_[True, E[1:] != E[:-1]]
    seg = np.cumsum(change) - 1                                        # segment = one visit of one step
    first = np.where(change)[0]
    pos = np.arange(len(E)) - first[seg]
    # pass: direction of the energy sequence; a new pass starts when the direction flips (or a jump back)
    Eseg = E[first]
    d = np.sign(np.diff(Eseg))
    pass_id = np.r_[0, np.cumsum(np.r_[False, d[1:] != d[:-1]])] if len(Eseg) > 1 else np.zeros(1, int)
    passes = pass_id[seg]
    print(f'  {len(Eseg)} visits, {len(np.unique(E))} distinct energies {np.nanmin(E):.2f}..{np.nanmax(E):.2f} '
          f'nominal, {pass_id.max() + 1} passes')
    for p in range(pass_id.max() + 1):
        e = Eseg[pass_id == p]
        print(f'    pass {p}: {e[0]:.2f} -> {e[-1]:.2f}, {len(e)} visits')

    keep = pos >= SKIP
    df = pd.DataFrame(dict(E_nom=E, pass_=passes, keep=keep, gmd=gmd, mbar=mbar, delay=delay))
    st = df[df.keep].groupby(['E_nom', 'pass_']).agg(n=('gmd', 'size'), gmd_med=('gmd', 'median'),
                                                       mbar=('mbar', 'mean'), delay=('delay', 'mean'))
    st.to_csv(OUT / f'{RUN}_steps.csv')
    tot = df[df.keep].groupby('E_nom').size()
    print(f'  shots per step (all passes, after skipping {SKIP}): min {tot.min()}, median {int(tot.median())}, '
          f'max {tot.max()}, total kept {int(tot.sum())}')
    print('  per step:', ' '.join(f'{e:.2f}:{n}' for e, n in tot.items()))
    for name, v in [('gmd', gmd), ('mbar', mbar), ('delay', delay)]:
        if v is not None:
            print(f'  {name}: pct 5/50/95 = {np.round(np.nanpercentile(v, [5, 50, 95]), 3)}, '
                  f'NaN {np.isnan(v).sum()}')
