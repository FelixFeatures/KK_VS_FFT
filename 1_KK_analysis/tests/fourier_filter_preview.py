"""11.12.2026 (local, Mac): from db/fourier_survey/mean_frames_between.npz (tests/fourier_survey_export.py on jhub, then
vsbridge pull). Figure -> db/plots/fourier_orders/. Run from the repo root: .venv/bin/python 1_KK_analysis/tests/fourier_filter_preview.py"""
import sys; sys.path[:0]=['1_KK_analysis/packages','common']
import os; os.makedirs('db/plots/fourier_orders', exist_ok=True)
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, analysis as an
z=np.load('db/fourier_survey/mean_frames_between.npz')
E=z['E']; cols=np.where((E>=22.9)&(E<=23.35))[0]
epp=abs(np.median(np.diff(E[cols]))); kt=4.135667696/epp
FY_BAND=(0.14,0.22); SB_T=(-287.0,213.0); TAPER='tukey0.2'
runs=sorted([int(r) for r in z['runs']],key=lambda r: float(z[f'{r}_mbar']))
fig,axs=plt.subplots(2,4,figsize=(20,8),layout='constrained')
for a,r in zip(axs.ravel(),runs):
    img=z[f'{r}_img'][:,cols].astype(float); n1,n2=img.shape
    F=np.abs(np.fft.fft2(img*np.outer(np.hanning(n1),np.hanning(n2)))); F/=F[0,0]
    H=an.band_filter(n1,n2,1.0,FY_BAND,(SB_T[0]/kt,SB_T[1]/kt),1.0,TAPER)
    f1=np.fft.fftshift(np.fft.fftfreq(n1)); t=np.fft.fftshift(np.fft.fftfreq(n2))*kt
    Fs,Hs=np.fft.fftshift(F),np.fft.fftshift(H)
    im=a.pcolormesh(t,f1,np.log10(Fs),vmin=-3.5,vmax=-0.5,shading='nearest',cmap='viridis')
    a.contour(t,f1,Hs,levels=[1e-6],colors='w',linewidths=1)
    a.contour(t,f1,Hs,levels=[0.999],colors='w',linewidths=1,linestyles='--')
    a.plot(-37,0.18,'r+',ms=10,mew=1.5)
    a.set(title=f'{r} ({max(float(z[f"{r}_mbar"]),0):.0f} mbar)',xlabel='t (fs)',ylabel='f1 (cycles/px)',ylim=(-0.05,0.45))
fig.colorbar(im,ax=axs,label='log10 |FFT| / DC',shrink=0.6)
fig.suptitle(f"PREVIEW (local, mean frames of 'between', E 22.9–23.35 eV): filter f1 {FY_BAND}, t {SB_T} fs, {TAPER}  —  "
             "solid = edge (0 outside), dashed = flat part (1 inside); red + = t0 −37 fs, f1 0.18")
fig.savefig('db/plots/fourier_orders/filter_preview.png',dpi=100)
