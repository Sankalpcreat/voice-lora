"""modal run say.py --d say/demo --run myvoice : speak each paragraph of say/demo/script.txt, three takes."""
import modal
app = modal.App("voice-lora-say")
vol = modal.Volume.from_name("voice-lora"); V = "/vol"; COMMIT = "300e426"
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .run_commands(
        "git clone https://github.com/OpenBMB/VoxCPM.git /opt/VoxCPM",
        f"cd /opt/VoxCPM && git checkout {COMMIT}",
    )
    .uv_pip_install("/opt/VoxCPM", "torch==2.10.0", "torchaudio==2.10.0", "torchcodec==0.10.0", "transformers==5.3.0", "tensorboardX", "pyyaml")
    .env({"HF_HOME": f"{V}/hf"})
)

@app.function(image=image, gpu="L40S", volumes={V: vol}, timeout=900)
def go(paras: list, seed: int, run: str, ckpt: str):
    import io, soundfile as sf
    from voxcpm import VoxCPM
    m = VoxCPM.from_pretrained(f"{V}/VoxCPM2", load_denoiser=False, lora_weights_path=f"{V}/runs/{run}/{ckpt}")
    out = {}
    for i, t in enumerate(paras):
        w = m.generate(text=t, seed=seed); b = io.BytesIO(); sf.write(b, w, m.tts_model.sample_rate, format="WAV"); out[f"p{i:02d}_s{seed}"] = b.getvalue()
    return out

@app.local_entrypoint()
def main(d: str, run: str, ckpt: str = "step_0001000", takes: int = 3):
    import os
    P = [p.strip() for p in open(f"{d}/script.txt").read().split("\n\n") if p.strip()]
    os.makedirs(f"{d}/takes", exist_ok=True)
    for r in go.starmap([(P, s, run, ckpt) for s in range(1, takes + 1)]):
        for k, b in r.items(): open(f"{d}/takes/{k}.wav", "wb").write(b)
