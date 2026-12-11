"""sim_ec.py -- stand-in for energy_cal in 03_simulation.ipynb: everything of energy_cal, but the functions that
read runs (load_setup, describe, load_run, plot_run, intensity_sums) serve the simulated runs of simulation.WORLD.

    import sim_ec as ec          # in 03 instead of `import energy_cal as ec`; the cells of 02 run unchanged
"""
import importlib

import numpy as np
import pandas as pd
import xarray as xr

import energy_cal as _ec
importlib.reload(_ec)                                                  # the current package version
globals().update({k: v for k, v in vars(_ec).items() if not k.startswith('__')})

import marana                                                          # noqa: E402
import simulation as sim                                               # noqa: E402

D1, D2 = marana.DIMS


def _sim_setup(setup, cal):
    if isinstance(setup, str) or setup is None:
        s, c = sim.setup_cal()
        return s, (c if cal is None or isinstance(cal, str) else cal)
    if cal is None or isinstance(cal, str):
        cal = sim.setup_cal()[1]
    return dict(setup), cal


def available():
    """The simulation has one 'calibration': the simulated one."""
    return ['simulation']


def load_setup(name=None):
    """(setup, calibration) of the simulation (any name)."""
    return sim.setup_cal()


def describe(name=None):
    P = sim.params(); s, c = sim.setup_cal()
    print(f'SIMULATION (settings name ignored: {name!r})')
    print(f'  angle {s["angle"]:.4f} deg (label), dark {s["dark"]} (label), ROI {s["roi"]}, regions {s["regions"]}')
    print(f'  lambda = {c["coef_nm"][1]:.5f} nm + ({c["coef_nm"][0]:.7f} nm/px) x (px - {c["px0"]:.0f}); '
          f'{c["dE_per_px_meV"]:.3f} meV/px')
    print('  runs ' + ', '.join(f'{r} ({p:g} mbar)' for r, p in P['RUNS'].items()) + f'; {P["N_SHOTS"]} shots each')


def load_run(run, setup, cal=None, regions=None, roi=None, dark=None, plot=False, vmin=None, vmax=None,
             recompute=False):
    """Like energy_cal.load_run, for a simulated run: lazy Dataset, one variable per region (train_id,
    marana_dim_1_<region>, marana_dim_2), coords per train E_nominal, E_real, gmd, mbar, saturated (lazy), on
    marana_dim_2 photon_energy, wavelength_nm."""
    setup, cal = _sim_setup(setup, cal)
    if roi is not None:
        setup['roi'] = _roi_px(roi, cal)
    if isinstance(regions, dict):
        setup['regions'] = marana.check_regions(regions, setup['roi'])
        names = list(setup['regions'])
    else:
        names = list(setup['regions']) if regions is None else list(regions)
    if dark is not None:
        setup['dark'] = int(dark)
    P = sim.params()
    if int(run) not in P['RUNS']:
        raise KeyError(f'run {run} is not simulated: SIM["RUNS"] = {list(P["RUNS"])}')
    r1, r2 = setup['roi'][D1], setup['roi'][D2]
    rows, cols = np.arange(r1.start, r1.stop), np.arange(r2.start, r2.stop)
    full = sim.frames_da(int(run), rows, cols)
    ds = xr.Dataset({k: full.sel({D1: slice(setup['regions'][k].start, setup['regions'][k].stop - 1)})
                     .rename({D1: f'{D1}_{k}'}) for k in names})
    sh = sim.shots(int(run))
    e_real = np.full(len(sh['train_id']), P['E0'])
    ds = ds.assign_coords(E_nominal=('train_id', np.round(1.0445 * e_real + 0.2482, 2)), E_real=('train_id', e_real),
                          gmd=('train_id', sh['gmd']), mbar=('train_id', sh['mbar']),
                          saturated=('train_id', (full.max((D1, D2)) >= P['SAT']).data))
    ds = ds.assign_coords(photon_energy=(D2, energy(cal, cols)), wavelength_nm=(D2, wavelength(cal, cols)))
    ds.photon_energy.attrs['units'] = 'eV'
    ds.attrs.update(run=int(run), settings=setup.get('name', 'simulation'), dark=setup['dark'],
                    angle_deg=setup['angle'], simulated=1,
                    roi=str({k: (v.start, v.stop) for k, v in setup['roi'].items()}),
                    regions=str({k: (setup['regions'][k].start, setup['regions'][k].stop) for k in names}))
    if plot:
        plot_run(run, setup, cal, names, vmin=vmin, vmax=vmax)
    return ds


def plot_run(run, setup, cal, names=None, vmin=None, vmax=None, recompute=False, n_trains=None):
    """Like energy_cal.plot_run (mean frame, ROI, regions, row profile, region spectra), for simulated runs; only
    the ROI is simulated, so the view is the ROI. n_trains is ignored (all simulated shots)."""
    import matplotlib.pyplot as plt
    setup, cal = _sim_setup(setup, cal)
    names = list(setup['regions']) if names is None else names
    colors = dict(signal='tab:orange', between='lightgrey', reference='tab:cyan')
    runs = [int(r) for r in np.atleast_1d(run)]
    r1, r2 = setup['roi'][D1], setup['roi'][D2]
    rows, cols = np.arange(r1.start, r1.stop), np.arange(r2.start, r2.stop)
    mean = sum(sim.mean_frame(r, rows, cols) for r in runs) / len(runs)
    view = xr.DataArray(mean, dims=(D1, D2), coords={D1: rows, D2: cols})
    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[5, 1, 0.12], height_ratios=[3, 1.2], wspace=0.04, hspace=0.05,
                          left=0.07, right=0.93, top=0.88, bottom=0.08)
    ax = fig.add_subplot(gs[0, 0]); axp = fig.add_subplot(gs[0, 1], sharey=ax)
    axs = fig.add_subplot(gs[1, 0], sharex=ax); axc = fig.add_subplot(gs[0, 2])
    v = view.values[np.isfinite(view.values)]
    lo = np.percentile(v, 1) if vmin is None else vmin
    hi = np.percentile(v, 99.5) if vmax is None else vmax
    im = ax.imshow(view.values, origin='lower', aspect='auto', cmap='magma', vmin=lo, vmax=hi,
                   extent=[cols[0] - 0.5, cols[-1] + 0.5, rows[0] - 0.5, rows[-1] + 0.5])
    prof = view.mean(D2)
    axp.semilogx(np.clip(prof.values, 1e-3, None), rows, 'k', lw=1)
    for k in names:
        s = setup['regions'][k]; c = colors.get(k, 'w')
        ax.add_patch(plt.Rectangle((r2.start, s.start), r2.stop - r2.start, s.stop - s.start, fill=False, ec=c, lw=1.5,
                                   label=f'{k} {s.start}:{s.stop}'))
        axp.axhspan(s.start, s.stop, color=c, alpha=0.3)
        spec = view.sel({D1: slice(s.start, s.stop - 1)}).mean(D1)
        axs.plot(cols, spec.values / max(np.nanmax(spec.values), 1e-9), color=c if k != 'between' else 'grey', lw=1,
                 label=k)
    ax.legend(fontsize=8, loc='upper right'); ax.set_ylabel(f'{D1} (px)')
    axp.set_title('rows (log)', fontsize=10)
    axp.tick_params(labelleft=False, labelbottom=False, labeltop=True, top=True, bottom=False)
    axs.set(ylabel='spectrum / max'); axs.legend(fontsize=8, loc='upper right')
    ax.tick_params(labelbottom=False, labeltop=True, top=True, bottom=True)
    ax.xaxis.set_label_position('top'); ax.set_xlabel(f'{D2} (px)')
    axs.tick_params(labelbottom=False)
    sec = axs.secondary_xaxis('bottom', functions=(lambda p: energy(cal, p), lambda e: pixel(cal, e)))
    sec.set_xlabel('photon energy (eV)')
    fig.colorbar(im, cax=axc, label='counts (mean over all shots)')
    fig.suptitle(f'SIMULATION: {"run " + str(runs[0]) if len(runs) == 1 else "mean of runs " + ", ".join(map(str, runs))}'
                 f', colour {lo:.1f} .. {hi:.1f}', fontsize=12)
    return fig


def intensity_sums(run, setup, n_blocks=4, skip=SKIP, edges=None, recompute=False, verbose=True):
    """Like energy_cal.intensity_sums (same Dataset), for a simulated run: sums of the ROI per (shot block,
    reference-intensity bin), per shot I_ref / gmd / saturated. Kept in memory (simulation.WORLD)."""
    edges = I_EDGES if edges is None else np.asarray(edges, float)
    setup, _ = _sim_setup(setup, None)
    P = sim.params()
    r1, r2 = setup['roi'][D1], setup['roi'][D2]
    rr = setup['regions']['reference']
    key = ('ibin', int(run), r1.start, r1.stop, r2.start, r2.stop, rr.start, rr.stop, n_blocks, skip, len(edges))
    cache = sim.WORLD.setdefault('cache', {})
    if recompute or key not in cache:
        rows, cols = np.arange(r1.start, r1.stop), np.arange(r2.start, r2.stop)
        da = sim.frames_da(int(run), rows, cols)
        N = da.sizes['train_id']
        blk = np.minimum(np.arange(N) * n_blocks // N, n_blocks - 1); blk[:skip] = -1
        ref = (rows >= rr.start) & (rows < rr.stop)
        I = np.full(N, np.nan); sat = np.zeros(N, bool)
        acc, cnt = {}, {}
        ch = int(P['CHUNK'])
        if verbose:
            print(f'simulated run {run}: one pass over {N} shots, binned by reference intensity')
        for s in range(0, N, ch):
            F = da.isel(train_id=slice(s, s + ch)).values
            for i, f in enumerate(F):
                j = s + i
                sat[j] = f.max() >= P['SAT']
                if blk[j] < 0:                          # saturated shots are kept (as energy_cal)
                    continue
                I[j] = float(np.nan_to_num(f[ref]).sum())
                k = (int(blk[j]), int(np.searchsorted(edges, I[j])))
                if k not in acc:
                    acc[k] = np.zeros(f.shape); cnt[k] = 0
                acc[k] += np.nan_to_num(f); cnt[k] += 1
        keys = sorted(acc)
        ext = np.r_[0.0, edges, np.inf]
        g = pd.DataFrame(dict(block=[k[0] for k in keys], ibin=[k[1] for k in keys],
                              I_lo=[float(ext[k[1]]) for k in keys], I_hi=[float(ext[k[1] + 1]) for k in keys],
                              n_shots=[int(cnt[k]) for k in keys]))
        S = np.stack([acc[k] for k in keys]).astype('float32')
        sh = sim.shots(int(run))
        ds = xr.Dataset({'sum': (('group', D1, D2), S), 'I_ref': ('shot', I), 'gmd': ('shot', sh['gmd']),
                         'saturated': ('shot', sat)},
                        coords={'group': np.arange(len(g)), D1: rows, D2: cols, 'train_id': ('shot', sh['train_id']),
                                **{c: ('group', g[c].values) for c in g.columns}})
        ds.attrs.update(run=int(run), mbar=float(np.nanmedian(sh['mbar'])), n_blocks=n_blocks,
                        ref_rows=(rr.start, rr.stop), n_trains=int(N))
        cache[key] = ds
    return cache[key]
