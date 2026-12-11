# QUEUE #1 -> 02_analysis.ipynb, new markdown + code cell directly AFTER cell id 'kk_od' (needs kk_phase, to_grid,
# KK_PAIRS, KK_SETUP, CAL, E_ZOOM, px_top from the cells above). Requested 10.12.2026 ("I want this plot only").
# --- markdown cell ---
# ### KK phase vs pressure
# Every shot gets the measured gas pressure (gauge reading as measured, `packages/pressure.py`); the shots of each gas
# run are summed per 0.1 mbar bin (one pass per run, cached in db/run_sums_p/). Per bin: OD = -ln[(S_bin / n_bin) /
# (S_0mbar / N_0mbar)] of the rows of `KKP_REGIONS` (summed as one region), then `phi_KK = -1/2 H[OD]` as in the cell
# above. One row per bin, the bins of a run stacked from low to high pressure (white line between runs; the y axis is
# the bin index, not a linear pressure scale). All shots after SKIP, saturated kept, no cut on shots per bin.
# --- code cell ---
import pressure as pr
importlib.reload(pr); importlib.reload(ec)

KKP_REGIONS = ['between']    # rows of these regions summed as ONE region, e.g. ['signal', 'between']
KKP_PAIRS = KK_PAIRS         # (gas run, 0 mbar run), from the KK cells above
KKP_LIM = None               # colour range +-KKP_LIM (rad); None: 99th percentile of |phase| in E_ZOOM

p_sums = {r: pr.pressure_sums(r, KK_SETUP) for r in dict.fromkeys(np.ravel(KKP_PAIRS))}   # cached after first time


def region_rows_sum(ds):
    """(bin, marana_dim_2): sums over the rows of KKP_REGIONS."""
    return sum(ds['sum'].sel(marana_dim_1=slice(s.start, s.stop - 1)).sum('marana_dim_1').values
               for s in (KK_SETUP['regions'][k] for k in KKP_REGIONS))


kkp = []                     # one dict per bin: run, p (mbar), n (shots), E, OD, phi
for g, v in sorted(KKP_PAIRS, key=lambda pv: float(np.median(p_sums[pv[0]].mbar))):
    Vs = region_rows_sum(p_sums[v]).sum(0) / p_sums[v].n_shots.values.sum()       # 0 mbar: all shots, mean per shot
    px = p_sums[g].marana_dim_2.values
    e = ec.energy(CAL, px)
    grid = np.arange(e.min(), e.max(), np.abs(np.diff(e)).min())
    S = region_rows_sum(p_sums[g])
    for k in np.argsort(p_sums[g].p_mean.values):
        n = int(p_sums[g].n_shots.values[k])
        with np.errstate(divide='ignore', invalid='ignore'):
            od = -np.log((S[k] / n) / Vs)
        od[~np.isfinite(od)] = np.nan
        OD = to_grid(px, od[None], grid)[0]
        kkp.append(dict(run=g, vac=v, p=float(p_sums[g].p_mean.values[k]), n=n, E=grid, OD=OD,
                        phi=kk_phase(OD[None])[0][0] if np.isfinite(OD).all() else np.full_like(OD, np.nan)))

E = kkp[0]['E']
PH = np.array([d['phi'] for d in kkp])
idx = np.arange(len(kkp) + 1) - 0.5
win = (E >= E_ZOOM[0]) & (E <= E_ZOOM[1]) if E_ZOOM else np.ones(len(E), bool)
lim = KKP_LIM or np.nanpercentile(np.abs(PH[:, win]), 99)
fig, ax = plt.subplots(figsize=(8, 9), layout='constrained')
dE = E[1] - E[0]
im = ax.pcolormesh(np.r_[E - dE / 2, E[-1] + dE / 2], idx, PH, cmap='twilight_shifted', vmin=-lim, vmax=lim)
fig.colorbar(im, ax=ax, label='phase KK (rad)')
starts = [i for i, d in enumerate(kkp) if i == 0 or d['run'] != kkp[i - 1]['run']]
for s in starts[1:]:
    ax.axhline(s - 0.5, color='w', lw=0.8)
ax.set_yticks(starts)
ax.set_yticklabels([f"{kkp[s]['run']}: {kkp[s]['p']:.1f} mbar" for s in starts], fontsize=8)
if ec.HE_LINES.get('1s3p'):
    ax.axvline(ec.HE_LINES['1s3p'], color='r', ls=':', lw=0.8)
if E_ZOOM:
    ax.set_xlim(*E_ZOOM)
px_top(ax)
ax.set(xlabel='photon energy (eV)', ylabel='bins sorted by pressure (one block per run)',
       title=f"{' + '.join(KKP_REGIONS)}: phase KK, every 0.1 mbar bin of every run\n"
             f"0 mbar {', '.join(sorted({str(d['vac']) for d in kkp}))}, {sum(d['n'] for d in kkp)} shots in {len(kkp)} bins")
plt.show()
