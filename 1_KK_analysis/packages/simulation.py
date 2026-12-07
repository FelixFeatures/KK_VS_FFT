"""simulation.py -- simulated Marana data for 03_simulation.ipynb, in the format 02_analysis.ipynb reads.

    import simulation as sim
    SIM = sim.defaults()                      # every parameter, documented in DEFAULTS below
    SIM.update(N_SHOTS=300, PIST_RAD=0.5)     # change what you want
    SIM = sim.match(SIM, gas=58402, vac=58405, settings='plan1')   # optional, jhub: take shapes from real runs
    sim.configure(SIM)                        # -> sim_ec / sim_an (the stand-ins for energy_cal / analysis) use it

The rotated, dark-subtracted ROI (marana_dim_1 = space, marana_dim_2 = energy) is built from fields, shot by shot:

    field(y, E) = a_s(y) e^{+i pi f1 y'} A(E) t(E)                       sample arm, through the gas
                + a_r(y) e^{-i pi f1 y'} A(E) e^{-2 pi i E tau / h} e^{i phi_j}   reference arm, past the gas
                + eta a_d(y) e^{+i pi f1 y'} A(E) [t(E) - t_bb]           light the line redirects (broad in y)
    I = |field|^2 (+ fringe harmonics on the cross term) -> x pulse energy -> instrument (Gauss along E) -> noise

A(E): SASE spectrum (Gaussian envelope x complex noise with the spike width), t(E) = exp(ln t),
ln t = -OD_bb p / 2 - i (S p / 2 pi) / (E - E_line + i Gamma / 2): OD(E) = -2 Re ln t, its integral over E is S p,
phase = Im ln t > 0 below the line (the sign convention of kk_phase in 02). y' = y - centre of the gap.
Every shot j has its own pulse energy (gamma distribution), pressure, centre energy and piston phi_j.

The truth of every run (OD, phase, with and without the instrument) comes from truth(run).
Simulated runs get their own numbers (SIM['RUNS'], default 9004xx for 584xx), so no cache or plot file of a real run
is ever touched; nothing of the simulation is written to disk.
"""
import numpy as np
import xarray as xr

HC = 1239.84198                     # eV nm
H_EVFS = 4.135667696                # eV fs
D1, D2 = 'marana_dim_1', 'marana_dim_2'

DEFAULTS = dict(
    # --- runs: number -> pressure (mbar); the 0 mbar run is the reference of all of them (Sunday 24.4 eV, F5)
    RUNS={900405: 0.0, 900404: 2.0, 900403: 10.0, 900400: 25.0, 900401: 50.0, 900402: 100.0, 900414: 200.0,
          900415: 400.0},
    VAC=900405,                     # the 0 mbar run
    DARK=900412,                    # only a label (the simulated frames are already dark subtracted)
    N_SHOTS=300,                    # shots per run (real runs: ~9900; memory and time grow with it)
    SEED=1,                         # same seed -> same data
    CHUNK=50,                       # shots per dask chunk
    # --- geometry (rotated frame), as plan1 / 02: ROI, regions, angle, calibration
    ROI=dict(marana_dim_1=slice(1100, 1600), marana_dim_2=slice(650, 1200)),
    REGIONS=dict(signal=slice(1100, 1360), between=slice(1360, 1460), reference=slice(1500, 1580)),
    ANGLE=79.8226,
    CAL=dict(coef_nm=[-0.0094450, 53.94059], px0=1000.0),       # lambda = 53.94059 - 0.009445 (px - 1000) nm
    # --- the two lobes along marana_dim_1: Gaussian core + Lorentzian tail (tail: fraction of the peak)
    SIG_Y0=1225.0, SIG_W=60.0, SIG_TAIL=4e-3, SIG_TAIL_W=60.0,  # sample lobe (through the gas)
    REF_Y0=1520.0, REF_W=10.0, REF_TAIL=2e-2, REF_TAIL_W=12.0,  # reference lobe (past the gas)
    REF_AMP=0.12,                   # reference / sample peak intensity
    COUNTS=4000.0,                  # counts at the sample-lobe peak for a mean shot at 0 mbar
    # --- FEL (SASE)
    E0=23.135,                      # eV, centre of the spectrum (58400: peak 23.135 eV)
    E0_JITTER=0.005,                # eV rms, shot to shot
    BW=0.13,                        # eV FWHM of the mean spectrum
    SPIKE=0.03,                     # eV, width of the SASE spikes (~ h / pulse length); None: smooth spectrum
    GMD_MEAN=4.0, GMD_K=4.0,        # pulse energy per shot (uJ): gamma distribution, mean and shape (k = 1/rel.var)
    # --- gas: 1s3p and a broadband loss, both proportional to the pressure
    E_LINE=23.08702,                # eV, He 1s3p
    GAMMA=0.020,                    # eV, effective line width (FWHM of the Lorentzian before the instrument)
    S_PER_MBAR=2.2e-4,              # eV, integral of OD over E per mbar (100 mbar: peak OD ~0.7)
    OD_BB_PER_MBAR=5.5e-3,          # broadband OD per mbar (58402: -ln T ~0.55 at 100 mbar)
    P_JITTER=0.03,                  # relative pressure spread per shot
    REDIR=0.0,                      # eta: amplitude of the redirected line light (0: none)
    REDIR_Y0=1225.0, REDIR_W=150.0,  # its profile along marana_dim_1 (broad)
    # --- interference of the two arms (fringes where both overlap: the gap)
    F1=0.18,                        # cycles/px along marana_dim_1 (fringe period 1 / F1 px)
    TAU=-30.0,                      # fs, delay of the reference arm -> tilt (58405: upper sideband at f2 ~ -0.03)
    PIST_RAD=0.5,                   # rad rms, piston phase per shot; None: uniform random (no stable phase)
    HARMONICS=(0.3, 0.15),          # amplitude of the 2nd, 3rd ... order on the cross term (0: pure cosine)
    GAP_Y0=1410.0,                  # centre of the gap (y' = y - GAP_Y0)
    # --- detector
    RES_PX=1.5,                     # px rms: instrument resolution along marana_dim_2 (Gauss)
    GAIN=1.0,                       # counts per detected photon (shot noise ~ sqrt(GAIN x I))
    READ_NOISE=3.0,                 # counts rms
    OFFSET=0.0,                     # counts: residual offset after the dark subtraction
    SAT=16383 * 0.95,               # counts: a shot with a pixel above is flagged saturated
)

WORLD = globals().get('WORLD', {})          # the configured parameters + caches; survives importlib.reload


def defaults():
    """A copy of DEFAULTS (dicts copied too)."""
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}


def configure(P):
    """Make P the world that sim_ec / sim_an simulate (clears the cached means)."""
    WORLD.clear()
    WORLD.update(P=dict(P), cache={})
    _workers_import()
    print(f'simulation: {len(P["RUNS"])} runs x {P["N_SHOTS"]} shots, 0 mbar run {P["VAC"]}, '
          f'ROI {P["ROI"][D1].start}:{P["ROI"][D1].stop} x {P["ROI"][D2].start}:{P["ROI"][D2].stop}, '
          f'fringes {1 / P["F1"]:.1f} px, tau {P["TAU"]:+.0f} fs, piston '
          f'{"uniform" if P["PIST_RAD"] is None else str(P["PIST_RAD"]) + " rad"}')
    return WORLD


def _workers_import():
    """With a dask.distributed client (jhub: FAB starts one), let its workers import this module: put packages/
    on their sys.path and reload the module there (they would otherwise fail to unpickle the frame tasks)."""
    import os
    try:
        from dask.distributed import default_client
        client = default_client()
    except (ImportError, ValueError):
        return
    pkg = os.path.dirname(os.path.abspath(__file__))

    def setup(pkg=pkg):
        import importlib
        import sys
        if pkg not in sys.path:
            sys.path.insert(0, pkg)
        if 'simulation' in sys.modules:
            importlib.reload(sys.modules['simulation'])
        else:
            importlib.import_module('simulation')
        return True

    try:
        client.run(setup)
        client.run_on_scheduler(setup)                                 # the scheduler unpickles the graph too
    except Exception as e:                                             # noqa
        print(f'simulation: could not prepare the dask workers ({type(e).__name__}: {e})')


def params():
    if not WORLD:
        raise RuntimeError('simulation not configured: sim.configure(SIM) in the parameters cell')
    return WORLD['P']


# ============================================================================================== energy axis
def wavelength(cal, px):
    return np.polyval(cal['coef_nm'], np.asarray(px, float) - cal['px0'])


def energy(cal, px):
    return HC / wavelength(cal, px)


def setup_cal(P=None):
    """(setup, cal) like ec.load_setup: the simulated settings."""
    P = P or params()
    lam = wavelength(P['CAL'], np.array([999.5, 1000.5]))
    epp = abs(HC / lam[1] - HC / lam[0])
    setup = dict(name='simulation', angle=float(P['ANGLE']), dark=int(P['DARK']), roi=dict(P['ROI']),
                 regions=dict(P['REGIONS']), sat_raw=16383, days=['simulation'])
    cal = dict(coef_nm=list(P['CAL']['coef_nm']), px0=P['CAL']['px0'], name='simulation',
               dE_per_px_meV=1e3 * epp, undulator_offset_meV=0.0)
    return setup, cal


# ============================================================================================== per-run, per-shot values
def _rng(*k):
    return np.random.default_rng([int(abs(x)) % (2 ** 32) for x in k])


def shots(run, P=None):
    """Per-shot values of a simulated run: train_id, gmd, mbar, E0, piston (arrays), cached in WORLD."""
    P = P or params()
    key = ('shots', run)
    c = WORLD.setdefault('cache', {})
    if key not in c:
        n = int(P['N_SHOTS'])
        r = _rng(P['SEED'], run, 1)
        p = float(P['RUNS'][run])
        gmd = r.gamma(P['GMD_K'], P['GMD_MEAN'] / P['GMD_K'], n)
        mbar = p * (1 + P['P_JITTER'] * r.standard_normal(n)) if p > 0 else 0.01 * r.standard_normal(n)
        e0 = P['E0'] + P['E0_JITTER'] * r.standard_normal(n)
        pist = (r.uniform(-np.pi, np.pi, n) if P['PIST_RAD'] is None
                else P['PIST_RAD'] * r.standard_normal(n))
        tid = 3_000_000_000 + 100_000 * (run % 1000) + np.arange(n)
        c[key] = dict(train_id=tid, gmd=gmd, mbar=mbar, E0=e0, piston=pist, p=p)
    return c[key]


# ============================================================================================== the physics
def ln_t(E, p, P):
    """ln of the field transmission of the sample arm at pressure p (mbar)."""
    S = P['S_PER_MBAR'] * p
    return -0.5 * P['OD_BB_PER_MBAR'] * p - 1j * (S / (2 * np.pi)) / (E - P['E_LINE'] + 0.5j * P['GAMMA'])


def _lobe(y, y0, w, tail, tw):
    return np.exp(-0.5 * ((y - y0) / w) ** 2) + tail / (1 + ((y - y0) / tw) ** 2)


def profiles(y, P):
    """Field amplitudes a_s, a_r, a_d along marana_dim_1 (sqrt of the intensity profiles)."""
    a_s = np.sqrt(_lobe(y, P['SIG_Y0'], P['SIG_W'], P['SIG_TAIL'], P['SIG_TAIL_W']))
    a_r = np.sqrt(P['REF_AMP'] * _lobe(y, P['REF_Y0'], P['REF_W'], P['REF_TAIL'], P['REF_TAIL_W']))
    a_d = np.exp(-0.5 * ((y - P['REDIR_Y0']) / P['REDIR_W']) ** 2)
    return a_s, a_r, a_d


def sase(E, e0, n, rng, P):
    """Complex spectral amplitudes A (n, len(E)): mean |A|^2 = Gaussian envelope (FWHM BW) around e0 per shot."""
    s = P['BW'] / 2.3548
    env = np.exp(-0.25 * ((E[None, :] - np.asarray(e0)[:, None]) / s) ** 2)      # amplitude: sqrt of the Gaussian
    if not P['SPIKE']:
        return env.astype(complex)
    dE = float(np.median(np.abs(np.diff(E))))
    z = rng.standard_normal((n, len(E))) + 1j * rng.standard_normal((n, len(E)))
    from scipy.ndimage import gaussian_filter1d
    sig = P['SPIKE'] / 2.3548 / dE
    z = gaussian_filter1d(z.real, sig, axis=1) + 1j * gaussian_filter1d(z.imag, sig, axis=1)
    z /= np.sqrt(np.mean(np.abs(z) ** 2))
    return env * z


def frames(run, y, x, idx, P=None, noise=True):
    """Simulated frames (len(idx), len(y), len(x)) float32 of shots idx of ``run``; y rows (marana_dim_1),
    x columns (marana_dim_2). Deterministic: the same shot gives the same frame whatever rows / columns are asked."""
    from scipy.ndimage import gaussian_filter1d
    P = P or params()
    sh = shots(run, P)
    idx = np.atleast_1d(idx)
    y = np.asarray(y, float); x = np.asarray(x, float)
    xs = np.arange(P['ROI'][D2].start, P['ROI'][D2].stop, dtype=float)       # SASE drawn on the full ROI columns
    Ef = energy(P['CAL'], xs)
    E = energy(P['CAL'], x)
    a_s, a_r, a_d = profiles(y, P)
    yp = y - P['GAP_Y0']
    car_s = np.exp(1j * np.pi * P['F1'] * yp)[:, None]
    car_r = np.exp(-1j * np.pi * P['F1'] * yp)[:, None]
    delay = np.exp(-2j * np.pi * E * P['TAU'] / H_EVFS)[None, :]
    out = np.empty((len(idx), len(y), len(x)), 'float32')
    for k, j in enumerate(idx):
        Af = sase(Ef, [sh['E0'][j]], 1, _rng(P['SEED'], run, 2, j), P)[0]       # on all ROI columns
        o = np.argsort(Ef)
        A = np.interp(E, Ef[o], Af.real[o]) + 1j * np.interp(E, Ef[o], Af.imag[o])
        p = max(sh['mbar'][j], 0.0)
        lt = ln_t(E, p, P)
        t = np.exp(lt)
        t_bb = np.exp(-0.5 * P['OD_BB_PER_MBAR'] * p)
        Fs = (a_s[:, None] * car_s) * (A * t)[None, :]
        Fr = (a_r[:, None] * car_r) * (A[None, :] * delay) * np.exp(1j * sh['piston'][j])
        Fd = P['REDIR'] * (a_d[:, None] * car_s) * (A * (t - t_bb))[None, :]
        Fsd = Fs + Fd
        I = np.abs(Fsd) ** 2 + np.abs(Fr) ** 2
        cross = Fsd * np.conj(Fr)
        I += 2 * cross.real
        mag = np.abs(cross)
        u = np.where(mag > 0, cross / np.where(mag > 0, mag, 1), 0)
        for n_, h in enumerate(P['HARMONICS'] or (), start=2):        # fringes not a pure cosine
            I += 2 * h * (mag * (u ** n_)).real
        I *= P['COUNTS'] * sh['gmd'][j] / P['GMD_MEAN']
        if P['RES_PX']:
            I = gaussian_filter1d(I, P['RES_PX'], axis=1)
        if noise:
            rn = _rng(P['SEED'], run, 3, j)
            I = I + np.sqrt(P['GAIN'] * np.clip(I, 0, None)) * rn.standard_normal(I.shape) \
                + P['READ_NOISE'] * rn.standard_normal(I.shape)
        out[k] = I + P['OFFSET']
    return out


def truth(run, P=None, E=None):
    """True response of ``run`` at its nominal pressure on the energy grid E (default: the ROI pixels):
    dict E, OD, phase (rad, Im ln t: > 0 below the line), OD_line / phase_line (line only), and OD_inst: the OD a
    perfect ratio of mean spectra would show after the instrument (mean SASE envelope, resolution RES_PX)."""
    from scipy.ndimage import gaussian_filter1d
    P = P or params()
    p = float(P['RUNS'][run])
    if E is None:
        x = np.arange(P['ROI'][D2].start, P['ROI'][D2].stop, dtype=float)
        E = energy(P['CAL'], x)
    E = np.asarray(E, float)
    lt = ln_t(E, p, P)
    lt_line = lt + 0.5 * P['OD_BB_PER_MBAR'] * p
    s = P['BW'] / 2.3548
    env = np.exp(-0.5 * ((E - P['E0']) / s) ** 2)
    sig = P['RES_PX'] or 0
    conv = (lambda v: gaussian_filter1d(v, sig)) if sig else (lambda v: v)
    od_inst = -np.log(conv(env * np.exp(2 * lt.real)) / conv(env))
    return dict(E=E, OD=-2 * lt.real, phase=lt.imag, OD_line=-2 * lt_line.real, phase_line=lt_line.imag,
                OD_inst=od_inst, mbar=p)


# ============================================================================================== lazy frames
def frames_da(run, rows, cols, P=None):
    """Lazy DataArray (train_id, marana_dim_1, marana_dim_2) float32 of the shots of ``run`` on these rows / columns
    (pixel index arrays of the rotated frame), chunked by CHUNK shots."""
    import sys
    import dask
    import dask.array as dsa
    try:                                                               # dask workers cannot import packages/
        import cloudpickle
        cloudpickle.register_pickle_by_value(sys.modules[__name__])
    except Exception:                                                  # noqa
        pass
    P = P or params()
    sh = shots(run, P)
    n = len(sh['train_id']); ch = int(P['CHUNK'])
    rows = np.asarray(rows); cols = np.asarray(cols)
    parts = []
    for s in range(0, n, ch):
        idx = np.arange(s, min(s + ch, n))
        d = dask.delayed(frames)(run, rows, cols, idx, P)
        parts.append(dsa.from_delayed(d, shape=(len(idx), len(rows), len(cols)), dtype='float32'))
    data = dsa.concatenate(parts, axis=0)
    return xr.DataArray(data, dims=('train_id', D1, D2),
                        coords={'train_id': sh['train_id'], D1: rows, D2: cols})


def mean_frame(run, rows, cols, P=None):
    """Mean over all shots (numpy), cached in WORLD per run / rows / columns."""
    P = P or params()
    key = ('mean', run, int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1]))
    c = WORLD.setdefault('cache', {})
    if key not in c:
        c[key] = frames_da(run, rows, cols, P).mean('train_id').compute().values
    return c[key]


# ============================================================================================== match to real runs
def match(P, gas, vac, settings='plan1', verbose=True):
    """Parameters P adjusted to the real runs ``gas`` / ``vac`` (jhub, cached mean frames + per-train values):
    ROI, regions, angle, calibration from ``settings``; lobe positions / widths / tails and the reference ratio from
    the row profile of the vac mean frame; spectrum centre and width from the reference region of vac; pressure,
    pulse-energy distribution and shot count of gas; line position / width / strength and the broadband OD from
    -ln[(signal / reference)_gas / (signal / reference)_vac] (mean frames); fringe frequency and delay from the
    sideband of the between region of vac. Prints what it took. Returns a new dict."""
    import energy_cal as ec
    import marana
    from scipy.optimize import curve_fit
    P = {k: (dict(v) if isinstance(v, dict) else v) for k, v in P.items()}
    setup, cal = ec.load_setup(settings)
    P.update(ROI=dict(setup['roi']), REGIONS=dict(setup['regions']), ANGLE=setup['angle'],
             CAL=dict(coef_nm=list(cal['coef_nm']), px0=cal['px0']))
    roi = setup['roi']
    rows = np.arange(roi[D1].start, roi[D1].stop); cols = np.arange(roi[D2].start, roi[D2].stop)
    dark = marana.mean_frame(setup['dark'])

    def rot(run):
        m = marana.straighten(marana.mean_frame(run) - dark, setup['angle'], mode='rotate')
        return m.sel({D1: slice(rows[0], rows[-1]), D2: slice(cols[0], cols[-1])}).values.astype(float)

    Mv, Mg = rot(vac), rot(gas)
    R = setup['regions']
    rsl = lambda k: slice(R[k].start - rows[0], R[k].stop - rows[0])
    ref_spec = np.nanmean(Mv[rsl('reference')], 0)
    E = energy(cal, cols)
    from scipy.ndimage import gaussian_filter1d
    sm = gaussian_filter1d(np.nan_to_num(ref_spec), 2)
    half = np.where(sm > 0.5 * sm.max())[0]                            # FWHM: outermost columns above half maximum
    bw = float(abs(E[half[-1]] - E[half[0]])) if len(half) > 1 else P['BW']
    top = sm > 0.5 * sm.max()
    e0 = float((sm[top] * E[top]).sum() / sm[top].sum())
    lit = ref_spec > 0.3 * np.nanmax(ref_spec)
    prof = np.nanmean(Mv[:, lit], 1)

    def lobe(y, a, y0, s, t, tw):
        return a * (np.exp(-0.5 * ((y - y0) / s) ** 2) + t / (1 + ((y - y0) / tw) ** 2))

    def fit_lobe(k, w0):
        m = np.zeros(len(rows), bool); m[rsl(k)] = True
        y0 = rows[m][np.nanargmax(prof[m])]
        p0 = [np.nanmax(prof[m]), y0, w0, 1e-3, w0]
        sel = np.abs(rows - y0) < 6 * w0
        popt, _ = curve_fit(lobe, rows[sel], np.nan_to_num(prof[sel]), p0=p0, maxfev=20000,
                            bounds=([0, y0 - 3 * w0, 1, 0, 1], [np.inf, y0 + 3 * w0, 10 * w0, 1, 20 * w0]))
        return popt

    ps, pr = fit_lobe('signal', 50.0), fit_lobe('reference', 10.0)
    # pressure, pulse energy of the gas run
    info = ec.train_info(gas, np.asarray(ec._fab().marana.load(daq_run=int(gas)).train_id.values))
    gmd = info['gmd'][np.isfinite(info['gmd'])]; mbar = float(np.nanmedian(info['mbar']))
    k_gmd = float(np.mean(gmd) ** 2 / np.var(gmd)) if len(gmd) > 10 else P['GMD_K']
    # line: ratio of ratios on the lit columns
    sg = np.nanmean(Mg[rsl('signal')], 0); rg = np.nanmean(Mg[rsl('reference')], 0)
    sv = np.nanmean(Mv[rsl('signal')], 0); rv = ref_spec
    with np.errstate(divide='ignore', invalid='ignore'):
        od = -np.log((sg / rg) / (sv / rv))
    ok = lit & np.isfinite(od)

    def od_model(e, el, g, s, bb):
        return bb + (s / np.pi) * (g / 2) / ((e - el) ** 2 + (g / 2) ** 2)

    try:
        popt, _ = curve_fit(od_model, E[ok], od[ok], p0=[P['E_LINE'], P['GAMMA'], P['S_PER_MBAR'] * mbar,
                                                          P['OD_BB_PER_MBAR'] * mbar], maxfev=20000)
        el, g, s, bb = popt
    except Exception as e:                                             # noqa
        print(f'line fit failed ({e}): line parameters kept'); el, g, s, bb = (P['E_LINE'], P['GAMMA'],
                                                                              P['S_PER_MBAR'] * mbar,
                                                                              P['OD_BB_PER_MBAR'] * mbar)
    # fringes: sideband of the between region of vac (mean frame)
    B = np.nan_to_num(Mv[rsl('between')]); n1, n2 = B.shape
    PW = np.fft.fftshift(np.abs(np.fft.fft2(B * np.outer(np.hanning(n1), np.hanning(n2)))) ** 2)
    f1 = np.fft.fftshift(np.fft.fftfreq(n1)); f2 = np.fft.fftshift(np.fft.fftfreq(n2))
    band = (f1 > 0.08) & (f1 < 0.3)
    i, j = np.unravel_index(np.argmax(PW[band]), PW[band].shape)
    fr1, fr2 = float(f1[band][i]), float(f2[j])
    epp = float(np.median(np.abs(np.diff(E))))
    tau = fr2 / epp * H_EVFS                      # sideband of the simulation at f2 = +TAU x (dE/dpx) / h
    P.update(SIG_Y0=ps[1], SIG_W=ps[2], SIG_TAIL=ps[3], SIG_TAIL_W=ps[4],
             REF_Y0=pr[1], REF_W=pr[2], REF_TAIL=pr[3], REF_TAIL_W=pr[4], REF_AMP=pr[0] / ps[0],
             COUNTS=float(ps[0]), E0=e0, BW=bw, GMD_MEAN=float(np.mean(gmd)), GMD_K=k_gmd,
             E_LINE=float(el), GAMMA=abs(float(g)), S_PER_MBAR=float(s) / max(mbar, 1e-9),
             OD_BB_PER_MBAR=float(bb) / max(mbar, 1e-9), F1=abs(fr1), TAU=float(tau),
             GAP_Y0=float((R['between'].start + R['between'].stop) / 2))
    if verbose:
        print(f'match {gas} / {vac} ({settings}): sample lobe y0 {ps[1]:.0f} w {ps[2]:.0f} px, reference y0 {pr[1]:.0f}'
              f' w {pr[2]:.0f} px, ratio {pr[0] / ps[0]:.3f}, peak {ps[0]:.0f} counts; spectrum {e0:.4f} eV, '
              f'FWHM {1e3 * bw:.0f} meV; gas {mbar:.1f} mbar, GMD {np.mean(gmd):.2f} uJ (k {k_gmd:.1f}); line '
              f'{el:.4f} eV, Gamma {1e3 * abs(g):.1f} meV, S {s:.2e} eV, OD_bb {bb:.3f}; fringes f1 {abs(fr1):.3f}'
              f' cycles/px, f2 {fr2:+.4f} -> tau {tau:+.1f} fs')
        print('   kept from the defaults: SASE spike width, piston, harmonics, redirection, noise, resolution '
              '(set them in the parameters cell)')
    return P
