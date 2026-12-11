"""11.12.2026 (local, Mac): from db/fourier_survey/mean_frames_between.npz (tests/fourier_survey_export.py on jhub, then
vsbridge pull). Figure -> db/plots/fourier_orders/. Run from the repo root: .venv/bin/python 1_KK_analysis/tests/fourier_orders_t_strips.py"""
import os; os.makedirs('db/plots/fourier_orders', exist_ok=True)
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
z=np.load('db/fourier_survey/mean_frames_between.npz')
E=z['E']; cols=np.where((E>=22.9)&(E<=23.35))[0]
epp=abs(np.median(np.diff(E[cols]))); kt=4.135667696/epp
runs=sorted([int(r) for r in z['runs']],key=lambda r: float(z[f'{r}_mbar']))
cm=plt.cm.viridis(np.linspace(0,0.95,len(runs)))
fig,ax=plt.subplots(2,3,figsize=(17,9))
T=np.arange(0,400,1.0); out={}
for k,r in enumerate(runs):
    img=z[f'{r}_img'][:,cols].astype(float); n1,n2=img.shape
    F=np.abs(np.fft.fft2(img*np.outer(np.hanning(n1),np.hanning(n2)))); F/=F[0,0]
    f1=np.fft.fftshift(np.fft.fftfreq(n1)); t=np.fft.fftshift(np.fft.fftfreq(n2))*kt; F=np.fft.fftshift(F)
    p=float(z[f'{r}_mbar']); lab=f'{r} {max(p,0):.0f} mbar'; c='k' if r==58405 else cm[k]; lw=2 if r==58405 else 1.2
    rows=lambda lo,hi: (f1>=lo)&(f1<=hi)
    for j,(lo,hi,tc,name) in enumerate([(0.15,0.21,-37,'+1 order (f1 0.15–0.21)'),(0.33,0.39,-74,'+2 order (f1 0.33–0.39)'),(-0.03,0.03,0,'DC (f1 ±0.03)')]):
        s=np.sqrt((F[rows(lo,hi)]**2).sum(0)); nz=np.sqrt((F[rows(0.24,0.30)]**2).sum(0))  # noise: empty band between orders
        a=ax[0,j]; a.semilogy(t,s,color=c,lw=lw,label=lab)
        if r==58405: a.semilogy(t,nz,color='0.6',ls='--',lw=1,label='noise (f1 0.24–0.30, 0 mbar)')
        a.axvline(tc,color='r',ls=':'); a.set_title(name+': |F| along t, /DC'); a.set_xlabel('t (fs)')
        # shape normalised to peak, and energy fraction inside |t - tpk| <= T
        ipk=np.argmax(s*(abs(t-tc)<30)); tp=t[ipk]
        e=(s**2-np.median(nz**2)).clip(0); frac=np.array([e[abs(t-tp)<=x].sum() for x in T])/e.sum()
        b=ax[1,j] if j<2 else None
        if j<2:
            b.plot(T,frac,color=c,lw=lw,label=lab)
            out.setdefault(j,[]).append((r,p,tp,T[np.argmax(frac>=0.9)],T[np.argmax(frac>=0.95)],T[np.argmax(frac>=0.99)]))
        if j==0:
            ax[1,2].semilogy(t-tp,s/s[ipk],color=c,lw=lw,label=lab)
for j in (0,1):
    ax[1,j].set_title(f"{'+1' if j==0 else '+2'}: fraction of |F|² (noise subtracted) within |t − t_peak| ≤ T"); ax[1,j].set_xlabel('T (fs)')
    for y in (0.9,0.95,0.99): ax[1,j].axhline(y,color='0.7',lw=0.8)
    ax[1,j].set_ylim(0,1.02)
ax[1,2].set_title('+1 shape: |F| / peak vs t − t_peak'); ax[1,2].set_xlabel('t − t_peak (fs)'); ax[1,2].set_xlim(-300,300); ax[1,2].set_ylim(3e-3,1.2)
ax[0,0].legend(fontsize=7); ax[1,0].legend(fontsize=7)
fig.suptitle("'between' mean frames (all shots), E 22.9–23.35 eV, Δt = 9.2 fs. Strip = rms over the f1 band. Shape panel is normalised to the peak for display only.")
fig.tight_layout(); fig.savefig('db/plots/fourier_orders/t_strips.png',dpi=105)
for j in (0,1):
    print('+1' if j==0 else '+2','run p t_peak T90 T95 T99')
    for o in out[j]: print('  ',o[0],f'{o[1]:6.1f}',f'{o[2]:6.1f}',*o[3:])
