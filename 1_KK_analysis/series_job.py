"""Precompute job for a run series (SLURM, submitted by analysis.submit_series from notebook 01 or 02).

Argument: db/analysis/series_<name>.json (runs, dark, setup). Per run: the Marana mean frame over ALL shots
(marana.mean_frame, cached in db/marana_mean/); if a setup is given (calibration settings + ROI + regions + dark):
ec.intensity_sums (KK sums, db/run_sums_ibin/) and pressure.pressure_sums (db/run_sums_p/), all shots, saturated
kept. One PNG per run (mean - dark, viridis) in db/plots/series/<name>/. Progress / result:
db/analysis/series_<name>_done.json (written after every run, so a crash keeps what is done).
"""
import json
import os
import sys
import time

P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'

if __name__ == '__main__':                       # guard: dask spawns its worker processes
    os.chdir(P + '/1_KK_analysis')
    sys.path.insert(0, P + '/common')
    sys.path.insert(0, P + '/1_KK_analysis/packages')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from fab.magic import config, beamtime, fl26tas   # noqa: F401  (finds ../fab_config.yaml, starts dask)
    import marana
    import energy_cal as ec
    import pressure as pr
    import analysis as an

    spec = json.load(open(sys.argv[1]))
    name, runs = spec['name'], spec['runs']
    setup = an._dec(spec['setup']) if spec.get('setup') else None
    dark = setup['dark'] if setup else spec.get('dark')
    out = an.paths.DB / 'plots' / 'series' / name
    out.mkdir(parents=True, exist_ok=True)
    done_f = an.ADIR / f'series_{name}_done.json'
    done = dict(name=name, id=os.environ.get('SLURM_JOB_ID'), runs=runs, ok=[], failed={}, started=time.time(),
                plots=str(out.relative_to(an.paths.PROJECT)), setup=bool(setup))
    t0 = time.time()
    bg = None
    if dark is not None:
        print(f'dark {dark}: mean frame  [{time.time() - t0:.0f} s]', flush=True)
        bg = np.asarray(marana.mean_frame(int(dark)), 'float32')
    for r in runs:
        try:
            print(f'---- run {r}: mean frame  [{time.time() - t0:.0f} s]', flush=True)
            m = np.asarray(marana.mean_frame(int(r)), 'float32')
            img = m - bg if bg is not None else m
            fig, ax = plt.subplots(figsize=(7, 6), layout='constrained')
            lo, hi = np.nanpercentile(img, [1, 99.5])
            im = ax.imshow(img, origin='lower', cmap='viridis', vmin=lo, vmax=hi)
            fig.colorbar(im, ax=ax, label='counts / shot')
            ax.set(title=f'run {r}: mean of all shots' + (f' - dark {dark}' if bg is not None else ''),
                   xlabel='marana_dim_2 (px, raw)', ylabel='marana_dim_1 (px, raw)')
            fig.savefig(out / f'mean_{r}.png', dpi=90); plt.close(fig)
            if setup:
                print(f'     run {r}: KK sums (intensity_sums)  [{time.time() - t0:.0f} s]', flush=True)
                ec.intensity_sums(int(r), setup)
                print(f'     run {r}: pressure sums  [{time.time() - t0:.0f} s]', flush=True)
                pr.pressure_sums(int(r), setup)
            done['ok'].append(int(r))
        except Exception as e:                                         # noqa: keep going with the other runs
            done['failed'][str(r)] = f'{type(e).__name__}: {e}'[:300]
            print(f'run {r} FAILED: {e}', flush=True)
        done['seconds'] = round(time.time() - t0)
        an._write_json(done_f, done)
    done['finished'] = time.time()
    an._write_json(done_f, done)
    print(f'done after {time.time() - t0:.0f} s: {len(done["ok"])} ok, {len(done["failed"])} failed; plots in {out}',
          flush=True)
