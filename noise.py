"""python noise.py myvoice : how clean are the recordings, the clips and the samples?"""
import sys
import soundfile as sf,numpy as np,glob,os,json,statistics as st
def m(p):
    x,sr=sf.read(p,dtype="float32"); x=x.mean(1) if x.ndim>1 else x
    h=sr//50;n=len(x)//h;f=x[:n*h].reshape(n,h);db=20*np.log10(np.sqrt((f**2).mean(1))+1e-7)
    sp=np.percentile(db,90);q=np.sort(db)[:max(5,n//20)];nz=np.median(q)
    # hiss: level above 6 kHz in the quietest frames
    idx=np.argsort(db)[:max(5,n//20)];S=np.abs(np.fft.rfft(f[idx]*np.hanning(h),axis=1))**2;fr=np.fft.rfftfreq(h,1/sr)
    return sp-nz, 10*np.log10(S[:,fr>6000].sum(1).mean()/S.sum(1).mean()+1e-9), float((np.abs(x)>.985).mean()*1e6)
print("speech-to-background gap in dB (higher = cleaner)")
for r in "123456789":
    if not glob.glob(f"data/clips/r{r}_*.wav"): continue
    v=[m(p)[0] for p in sorted(glob.glob(f"data/clips/r{r}_*.wav"))]; raw=m(f"mine/rec{r}.wav")
    print("rec",r,"raw %.0f"%raw[0],"clips median %.0f min %.0f"%(st.median(v),min(v)))
for d in sorted(glob.glob(f"samples/{sys.argv[1]}/*")):
    v={os.path.basename(p)[:-4]:round(m(p)[0]) for p in sorted(glob.glob(d+"/*.wav"))}; print(os.path.basename(d),"median",st.median(v.values()),v,"clipped ppm",round(max(m(p)[2] for p in glob.glob(d+"/*.wav"))))
