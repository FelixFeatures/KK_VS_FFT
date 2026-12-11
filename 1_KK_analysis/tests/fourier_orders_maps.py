"""11.12.2026 (local, Mac): from db/fourier_survey/mean_frames_between.npz (tests/fourier_survey_export.py on jhub, then
vsbridge pull). Figure -> db/plots/fourier_orders/. Run from the repo root: .venv/bin/python 1_KK_analysis/tests/fourier_orders_maps.py"""
import os; os.makedirs('db/plots/fourier_orders', exist_ok=True)
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
z=np.load('db/fourier_survey/mean_frames_between.npz')
E=z['E']; cols=np.where((E>=22.9)&(E<=23.35))[0]
epp=abs(np.median(np.diff(E[cols]))); kt=4.135667696/epp
runs=[58405,58403,58414]
fig,ax=plt.subplots(2,3,figsize=(15,8.5),gridspec_kw=dict(height_ratios=[1.3,1]))
for k,r in enumerate(runs):
    img=z[f'{r}_img'][:,cols].astype(float); n1,n2=img.shape
    F=np.abs(np.fft.fft2(img*np.outer(np.hanning(n1),np.hanning(n2))))/None if False else np.abs(np.fft.fft2(img*np.outer(np.hanning(n1),np.hanning(n2))))
    F/=F[0,0]; f1=np.fft.fftshift(np.fft.fftfreq(n1)); t=np.fft.fftshift(np.fft.fftfreq(n2))*kt; Fs=np.fft.fftshift(F)
    a=ax[0,k]; m=a.pcolormesh(t,f1,np.log10(Fs),vmin=-4,vmax=0,shading='nearest',cmap='magma')
    for o in (1,2,3):
        for s in (1,-1):
            a.plot(s*o*-37,s*o*0.18,'o',mfc='none',mec='c',ms=12)
        a.text(o*-37+15,o*0.18,f'+{o}',color='c')
    a.set_title(f'run {r}, {float(z[f"{r}_mbar"]):.0f} mbar: log10 |FFT|/DC'); a.set_xlabel('t (fs)'); a.set_ylabel('f1 (cycles/px)')
    # f1 profile: max over t window around each order
    b=ax[1,k]; sel=np.abs(t)<=150
    b.semilogy(f1,Fs[:,sel].max(1),'k',lw=1)
    for o in (1,2,3): b.axvline(o*0.18,color='c',ls=':'); b.axvline(-o*0.18,color='c',ls=':')
    b.set_xlabel('f1 (cycles/px)'); b.set_ylabel('max over |t|≤150 fs'); b.set_ylim(1e-4,1.5)
    i1=np.argmin(abs(f1-0.18)); i2=np.argmin(abs(f1-0.36)); j1=np.argmin(abs(t+37)); 
    a1=Fs[i1].max(); a2=Fs[i2].max(); b.set_title(f'+2/+1 = {a2/a1:.2f}, t(+2) = {t[np.argmax(Fs[i2])]:.0f} fs')
fig.colorbar(m,ax=ax[0,:].tolist(),shrink=0.8)
fig.suptitle("'between' mean frame, E 22.9–23.35 eV (100 rows × 110 px; Δt = 9.2 fs, Δf1 = 0.01). Circles: orders n·(0.18, −37 fs)")
fig.savefig('db/plots/fourier_orders/orders.png',dpi=110,bbox_inches='tight')
