"""Same model, same seeds, different speaking settings: which gives the cleanest sound?"""
import modal
from train import image, vol, V, LINES
app = modal.App("voice-lora-tune")

@app.function(image=image.add_local_python_source("train"), gpu="L40S", volumes={V: vol}, timeout=900)
def go(run: str, ckpt: str, combos: list):
    import io, time, soundfile as sf
    from voxcpm import VoxCPM
    m = VoxCPM.from_pretrained(f"{V}/VoxCPM2", load_denoiser=False, lora_weights_path=f"{V}/runs/{run}/{ckpt}")
    out = {}
    for steps, cfg in combos:
        t = time.time()
        for k in ("tech", "para"):
            for seed in (1, 2):
                w = m.generate(text=LINES[k], seed=seed, inference_timesteps=steps, cfg_value=cfg)
                b = io.BytesIO(); sf.write(b, w, m.tts_model.sample_rate, format="WAV"); out[f"t{steps}_c{cfg}/{k}_{seed}"] = b.getvalue()
        print("TIME", steps, cfg, round(time.time() - t, 1), flush=True)
    return out

@app.local_entrypoint()
def main(run: str = "myvoice", ckpt: str = "step_0000600"):
    import os
    C = [(10, 2.0), (25, 2.0), (50, 2.0), (10, 1.5), (25, 1.5), (25, 2.5)]
    for r in go.starmap([(run, ckpt, C[i::3]) for i in range(3)]):
        for k, b in r.items():
            p = f"samples/tune_{run}/{k}.wav"; os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(b)
