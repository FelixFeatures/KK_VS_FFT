"""11.12.2026 (local, Mac): from db/fourier_survey/mean_frames_between.npz (tests/fourier_survey_export.py on jhub, then
vsbridge pull). Figure -> db/plots/fourier_orders/. Run from the repo root: .venv/bin/python 1_KK_analysis/tests/fourier_orders_f1_profile.py"""
import os; os.makedirs('db/plots/fourier_orders', exist_ok=True)
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
z=np.load('db/fourier_survey/mean_frames_between.npz')
E=z['E']; cols=np.where((E>=22.9)&(E<=23.35))[0]
epp=abs(np.median(np.diff(E[cols]))); kt=4.135667696/epp
runs=sorted([int(r) for r in z['runs']],key=lambda r: float(z[f'{r}_mbar']))
cm=plt.cm.viridis(np.linspace(0,0.95,len(runs)))
fig,ax=plt.subplots(1,2,figsize=(14,4.5))
for k,r in enumerate(runs):
    img=z[f'{r}_img'][:,cols].astype(float); n1,n2=img.shape
    F=np.abs(np.fft.fft2(img*np.outer(np.hanning(n1),np.hanning(n2)))); F/=F[0,0]
    f1=np.fft.fftshift(np.fft.fftfreq(n1)); t=np.fft.fftshift(np.fft.fftfreq(n2))*kt; F=np.fft.fftshift(F)
    sel=abs(t+37)<=200; s=np.sqrt((F[:,sel]**2).sum(1)); nz=np.sqrt((F[:,abs(t-300)<=200]**2).sum(1))
    c='k' if r==58405 else cm[k]; p=max(float(z[f'{r}_mbar']),0)
    ax[0].semilogy(f1,s,color=c,lw=2 if r==58405 else 1.2,label=f'{r} {p:.0f} mbar')
    if r==58405: ax[0].semilogy(f1,nz,'--',color='0.6',label='t far from orders (t 100–500 fs), 0 mbar')
    m=(f1>0.05)&(f1<0.33); ax[1].plot(f1[m],s[m]/s[m].max(),color=c,lw=2 if r==58405 else 1.2)
    print(r,p,'n1',n1,'FWHM bins', ((s[m]/s[m].max())>0.5).sum(), 'f1 where >3x floor:', f1[m][s[m]>3*np.median(nz)][[0,-1]] if (s[m]>3*np.median(nz)).any() else None)
for a in ax:
    for x in (0.12,0.24): a.axvline(x,color='r',ls=':')
    for x in (0.15,0.21): a.axvline(x,color='orange',ls=':')
ax[0].set(xlabel='f1 (cycles/px)',ylabel='|F| rms over t0 ± 200 fs, /DC',title='along f1 (rows): t0 ± 200 fs'); ax[0].legend(fontsize=7)
ax[1].set(xlabel='f1 (cycles/px)',ylabel='/ peak (display only)',title='+1 order, normalised to its peak, f1 0.05–0.33'); ax[1].set_yscale('log')
fig.suptitle("'between' mean frames (100 rows, Δf1 = 0.01). Orange: current VIS window 0.15–0.21; red: 0.12–0.24")
fig.tight_layout(); fig.savefig('db/plots/fourier_orders/f1_profile.png',dpi=105)
