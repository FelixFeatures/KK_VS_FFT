"""sim_an.py -- stand-in for analysis in 03_simulation.ipynb: everything of analysis, but without caches on disk
and without the full-data SLURM job (shot_image, hann_fft2, sideband, phase_sums, intensity_sums compute directly,
always all simulated shots; publish, schedule, chunks, status, pool are no-ops), so simulated runs never touch the
caches or the job state of real runs.

    import sim_an as an          # in 03 instead of `import analysis as an`; the cells of 02 run unchanged
"""
import importlib

import numpy as np

import analysis as _an
importlib.reload(_an)                                                  # the current package version
globals().update({k: v for k, v in vars(_an).items() if not k.startswith('__')})

import simulation as sim                                               # noqa: E402


CHUNK = None                                    # the simulation always uses all its (few) shots


def set_chunk(n):
    """No chunk mode in the simulation: all simulated shots."""


def publish(section, **settings):
    """No full-data job in the simulation (nothing written to db/analysis/state.json)."""


def schedule(delay=None):
    return None


def cancel():
    pass


def ensure_worker(script=None):
    print('simulation: no background worker (everything is computed in the notebook)')


def stop_worker():
    pass


def status(pairs=None, pool=None):
    P = sim.params()
    print(f'simulation: all {P["N_SHOTS"]} shots per run, computed in the notebook (no chunks, no full-data job)')
    for g, v in (pairs or []):
        print(f'simulated pair {g} ({P["RUNS"][g]:g} mbar) / {v} ({P["RUNS"][v]:g} mbar): {P["N_SHOTS"]} shots each')


def pool_pairs(pairs, rt=None):
    return []


def pool_ready(pool):
    return []


def ready_runs(state=None):
    return set()


def intensity_sums(run, setup, n_blocks=4, recompute=False):
    """analysis.intensity_sums for a simulated run: sim_ec.intensity_sums (in memory, all shots)."""
    import sim_ec
    return sim_ec.intensity_sums(run, setup, n_blocks, recompute=recompute)


def shot_image(run, da, f, setup, uniform_e=False, recompute=False, who='notebook'):
    """2D image (numpy) and title of a selection f (None: mean of all shots, slice: mean of these, int: one shot),
    computed (means kept in memory)."""
    key = ('shot', int(run), da.attrs.get('region'), spec(f), bool(uniform_e), da.shape)
    cache = sim.WORLD.setdefault('cache', {})
    if recompute or key not in cache:
        if f is None or isinstance(f, slice):
            sub = _select(da, f)
            cache[key] = (sub.astype('float32').mean('train_id').compute().values,
                          f'mean of {sub.sizes["train_id"]} shots')
        else:
            one = da.isel(train_id=int(f))
            cache[key] = (one.astype('float32').compute().values, f'shot {int(f)} (train_id {int(one.train_id)})')
    return cache[key]


def hann_fft2(da, FRAMES=None, SUBTRACT_MEAN=False, PAD_POW2=True, AVERAGE='incoherent', run=None, setup=None,
              uniform_e=False, recompute=False):
    """analysis.hann_fft2 without the caches (run / setup ignored)."""
    return _an.hann_fft2(da, FRAMES, SUBTRACT_MEAN, PAD_POW2, AVERAGE)


def sideband(run, da, setup, band, uniform_e=False, recompute=False, who='notebook'):
    """Sideband (f1, f2): maximum inside band of |FFT(mean frame x Hann)|^2 (as analysis.sideband)."""
    d1, d2 = da.dims[-2:]
    img = np.nan_to_num(shot_image(run, da, None, setup, uniform_e)[0])
    n1, n2 = img.shape
    dx1 = float(np.median(np.diff(da[d1].values))); dx2 = float(np.median(np.diff(da[d2].values)))
    Pw = np.fft.fftshift(np.abs(np.fft.fft2(img * np.outer(np.hanning(n1), np.hanning(n2)))) ** 2)
    return peak_in_band(Pw, np.fft.fftshift(np.fft.fftfreq(n1, dx1)), np.fft.fftshift(np.fft.fftfreq(n2, dx2)), band)


def phase_sums(run, da, setup, band, frames=None, uniform_e=False, recompute=False, who='notebook', f2_range=None,
               taper='hann'):
    """analysis.phase_sums without the cache: dict A, C, Cp, ns, sideband, dx."""
    import dask
    d1, d2 = da.dims[-2:]
    n1, n2 = da.sizes[d1], da.sizes[d2]
    dx1 = float(np.median(np.diff(da[d1].values))); dx2 = float(np.median(np.diff(da[d2].values)))
    f1, f2 = sideband(run, da, setup, band, uniform_e)
    _an._pickle_by_value()
    sub = _select(da, frames)
    win = np.outer(np.hanning(n1), np.hanning(n2)).astype('float32')
    H = band_filter(n1, n2, dx1, band, f2_range, dx2, taper)
    demod = np.exp(-2j * np.pi * f1 * np.arange(n1)[:, None] * dx1) * np.ones((1, n2))
    x = sub.astype('float32').data.rechunk({1: -1, 2: -1})
    parts = dask.compute(*[dask.delayed(_an._bp_block)(b, win, H, demod) for b in x.to_delayed().ravel()])
    ns = sum(p[3] for p in parts)
    return dict(A=sum(p[0] for p in parts) / ns, C=sum(p[1] for p in parts) / ns, Cp=sum(p[2] for p in parts) / ns,
                ns=ns, sideband=(f1, f2), dx=(dx1, dx2))


def submit_series(name, runs, dark=None, setup=None, delay=0, time_limit=None):
    """No jobs in the simulation."""
    print('simulation: no series job')
    return None


def series_status(name):
    return {}
