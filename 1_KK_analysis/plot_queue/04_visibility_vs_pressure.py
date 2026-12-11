# QUEUE #4 -> 02_analysis.ipynb, new markdown + code cell directly AFTER queue #3 (needs VIS_F1, VIS_WIDTH from #3,
# FFT_RUNS, FFT_REGION, PAIRS, SETUP_RUNS, CAL). Requested 10.12.2026.
# --- markdown cell ---
# ### Fringe visibility vs pressure
# Definition: slide 13 of Results/KKR_V0.pptx (`packages/visibility.py`). Per energy column, FFT along the rows of
# `FFT_REGION` (x Hann along y); c_0 = iFFT[F W0], c_+1 = iFFT[F W+1] (side peak `VIS_F1`, width `VIS_WIDTH`, all t).
# One plot: coloured = 2 sum|c_+1| / sum c_0 after averaging k consecutive shots (|.| per group, biased by noise, ->
# coherent for large k); black = coherent V = 2 |sum c_+1| / sum c_0 (the definition, = k = all shots). Groups go into the 0.1 mbar bin of their mean
# measured pressure; big markers = whole run, dots = bins. Energy window `VIS_E` (columns summed). All shots after
# SKIP, saturated kept. One pass per run the first time (~50 s), then cached (db/visibility_p/).
# --- code cell ---
import pressure as pr
import visibility as vis
importlib.reload(pr); importlib.reload(vis)

VIS_KS = (1, 2, 3, 4, 5)     # shots averaged before the FFT (k = 1: single shots)
VIS_E = (23.00, 23.20)       # energy window (eV), its columns summed
VIS_VAC = PAIRS[0][1]

vis_s = {r: vis.visibility_sums(r, SETUP_RUNS, FFT_REGION, f1=VIS_F1, width=VIS_WIDTH, ks=VIS_KS)
         for r in FFT_RUNS}
vis_E = ec.energy(CAL, vis_s[FFT_RUNS[0]]['px'])
m_ = (vis_E >= VIS_E[0]) & (vis_E <= VIS_E[1])


def vis_value(S0, X, coherent):
    """2 sum_E (|X| or X) / sum_E S0 over the columns of VIS_E; S0, X: (..., px)."""
    num = np.abs(X[..., m_]).sum(-1) if coherent else X[..., m_].real.sum(-1)
    return 2 * num / S0[..., m_].sum(-1)


vis_runs = sorted(FFT_RUNS, key=lambda r: np.sum(vis_s[r]['k1_p'] * vis_s[r]['k1_n']) / vis_s[r]['k1_n'].sum())
kcol_ = {k: plt.get_cmap('plasma')(0.1 + 0.18 * (k - 1)) for k in VIS_KS}
fig, ax = plt.subplots(figsize=(11, 6.5), layout='constrained')
for k in VIS_KS:
    P, V, Pr, Vr = [], [], [], []
    for r in vis_runs:
        q = vis_s[r]
        P += list(q[f'k{k}_p'] + 0.05); V += list(vis_value(q[f'k{k}_S0'], q[f'k{k}_A1'], False))
        Pr.append(np.sum((q[f'k{k}_p'] + 0.05) * q[f'k{k}_n']) / q[f'k{k}_n'].sum())
        Vr.append(vis_value(q[f'k{k}_S0'].sum(0), q[f'k{k}_A1'].sum(0), False))
    ax.scatter(P, V, s=4, color=kcol_[k], alpha=0.25, lw=0)
    ax.plot(Pr, Vr, 'o-', color=kcol_[k], ms=6, label=f'2 Σ|c₊₁| / Σ c₀, k = {k} shot{"s" if k > 1 else ""} averaged, then |.|')
P, V, Pr, Vr = [], [], [], []
for r in vis_runs:
    q = vis_s[r]
    P += list(q['k1_p'] + 0.05); V += list(vis_value(q['k1_S0'], q['k1_S1'], True))
    Pr.append(np.sum((q['k1_p'] + 0.05) * q['k1_n']) / q['k1_n'].sum())
    Vr.append(vis_value(q['k1_S0'].sum(0), q['k1_S1'].sum(0), True))
ax.scatter(P, V, s=5, color='k', alpha=0.3, lw=0)
ax.plot(Pr, Vr, 's-', color='k', ms=8, lw=2.5, label='coherent V = 2 |Σ c₊₁| / Σ c₀ (definition)')
ax.set(xscale='symlog', xlim=(-1.5, 600), ylim=(0, 0.3), ylabel=f"fringe visibility, region '{FFT_REGION}'",
       xlabel=f'measured pressure (mbar); 0 mbar run {VIS_VAC} reads ≈ −0.6')
ax.grid(alpha=0.3); ax.legend(fontsize=8, loc='upper left')
ax.set_title(f'Fringe visibility vs pressure, {VIS_E[0]:.2f}-{VIS_E[1]:.2f} eV: big markers = whole run, dots = 0.1 '
             f'mbar bins\nside peak f1 = {VIS_F1} cycles/px, width {VIS_WIDTH}, all t', fontsize=11)
plt.show()
for r in vis_runs:
    print(f"{r}: {int(vis_s[r]['n_used'])} shots, left over at chunk ends per k "
          f"{[int(vis_s[r][f'k{k}_left']) for k in VIS_KS]}")
