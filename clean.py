"""Remove background noise from the training clips with DeepFilterNet (CPU only)."""
import modal
app = modal.App("voice-lora-clean")
dfi = (modal.Image.debian_slim(python_version="3.11").apt_install("curl", "ffmpeg")
  .run_commands("curl -fL -o /usr/local/bin/deep-filter https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-unknown-linux-musl && chmod +x /usr/local/bin/deep-filter"))

@app.function(image=dfi, cpu=4, timeout=600)
def df(files: dict, lim: int):
    import subprocess, os
    os.makedirs("/i", exist_ok=True); os.makedirs("/o", exist_ok=True)
    for k, b in files.items(): open("/i/x.wav", "wb").write(b); subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "/i/x.wav", "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", f"/i/{k}.wav"], check=True)
    os.remove("/i/x.wav")
    r = subprocess.run(["deep-filter", "-a", str(lim), "-D", "-o", "/o"] + [f"/i/{k}.wav" for k in files], capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stderr[-800:])
    return {k: open(f"/o/{k}.wav", "rb").read() for k in files}

@app.local_entrypoint()
def main(limit: int = 12):
    """data/clips -> data/clean_up/clips, with the same train.jsonl and val.jsonl."""
    import glob, os, shutil
    C = {os.path.basename(p)[:-4]: open(p, "rb").read() for p in glob.glob("data/clips/*.wav")}
    ks = sorted(C); d = "data/clean_up/clips"; os.makedirs(d, exist_ok=True)
    for r in df.starmap([({k: C[k] for k in ks[i::5]}, limit) for i in range(5) if ks[i::5]]):
        for k, b in r.items(): open(f"{d}/{k}.wav", "wb").write(b)
    for f in ("train.jsonl", "val.jsonl"): shutil.copy(f"data/{f}", f"data/clean_up/{f}")
    print("cleaned", len(C), "clips")
