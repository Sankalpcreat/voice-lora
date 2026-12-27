"""Pick the best take per paragraph, slow to the target pace without changing pitch, join with short pauses."""
import json,sys,subprocess,numpy as np,soundfile as sf
d,name=sys.argv[1:3];pace=float(sys.argv[3]) if len(sys.argv)>3 else 3.0
S=json.load(open(f"{d}/scores.json"));R=np.mean([v["sim"] for k,v in S.items() if k.startswith("real/")]);n=len([p for p in open(f"{d}/script.txt").read().split("\n\n") if p.strip()])
out=[]
for i in range(n):
    c={k:v for k,v in S.items() if k.startswith(f"p{i:02d}_")};med=np.median([v["wps"] for v in c.values()])
    for k,v in c.items(): print(k,"wer",v["wer"],"match",v["sim"],"wps",v["wps"],"mv",v["f0_sd_st"])
    k=min(c,key=lambda k:c[k]["wer"]*4-c[k]["sim"]+abs(c[k]["wps"]-med)*.3);v=c[k];t=float(np.clip(pace/v["wps"],.8,1.0));print("  ->",k,"tempo %.2f"%t)
    if v["wer"]>0: print("     heard:",v["heard"])
    subprocess.run(["ffmpeg","-v","error","-y","-i",f"{d}/takes/{k}.wav","-af",f"silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse,atempo={t:.3f},loudnorm=I=-18:TP=-2:LRA=11","-ar","48000","-ac","1",f"{d}/_{i}.wav"],check=True)
    y,_=sf.read(f"{d}/_{i}.wav",dtype="float32");f=480;y[:f]*=np.linspace(0,1,f);y[-f:]*=np.linspace(1,0,f);out+=[y,np.zeros(int(.55*48000),np.float32)]
sf.write(f"{d}/{name}.wav",np.concatenate(out[:-1]),48000,subtype="PCM_16")
subprocess.run(["ffmpeg","-v","error","-y","-i",f"{d}/{name}.wav","-af","loudnorm=I=-16:TP=-1.5","-ar","48000","-b:a","192k",f"{d}/{name}.mp3"],check=True)
print("real match %.2f"%R,"length",round(sf.info(f"{d}/{name}.wav").duration,1))
