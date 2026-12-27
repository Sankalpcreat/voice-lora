"""Train the no-reference-clip LoRA, then speak test lines with every checkpoint. Usage: modal run --detach train.py --run myvoice --steps 1200"""
import modal

app = modal.App("voice-lora-train")
vol = modal.Volume.from_name("voice-lora")
V = "/vol"
COMMIT = "300e426"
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

LINES = {
    "short": "Okay, so I looked at it again this morning, and I think we've been solving the wrong problem. Wait, are you telling me it was working the whole time?",
    "tech": "The new chip has ninety six gigabytes of memory, but the real bottleneck is how fast you can move data in and out of it.",
    "para": "So last weekend I finally tried fixing the old bike that's been sitting in the parking lot for, like, almost a year. The chain was completely rusted, both tyres were flat, and I had no idea what I was doing. I watched two videos, bought the wrong part, went back to the shop, and somehow, um, by the evening it was actually working. I rode it around the block once and felt like a genius.",
}


@app.function(image=image, gpu="L40S", volumes={V: vol}, timeout=3600, cpu=8, memory=32768)
def train(run: str, steps: int, lr: float, data: str = "data"):
    import subprocess, yaml, os

    out = f"{V}/runs/{run}"
    os.makedirs(out, exist_ok=True)
    cfg = dict(
        pretrained_path=f"{V}/VoxCPM2", train_manifest=f"{V}/{data}/train.jsonl", val_manifest=f"{V}/{data}/val.jsonl",
        sample_rate=16000, out_sample_rate=48000, batch_size=4, grad_accum_steps=4, num_workers=6,
        preprocessing_num_workers=4, num_iters=steps, max_steps=steps, log_interval=10, valid_interval=100,
        save_interval=200, learning_rate=lr, weight_decay=0.01, warmup_steps=50, max_batch_tokens=8192,
        max_grad_norm=1.0, save_path=out, tensorboard=f"{out}/tb", lambdas={"loss/diff": 1.0, "loss/stop": 1.0},
        lora=dict(enable_lm=True, enable_dit=True, enable_proj=False, r=32, alpha=32, dropout=0.0),
    )
    yaml.safe_dump(cfg, open(f"{out}/config.yaml", "w"))
    p = subprocess.Popen(["python", "scripts/train_voxcpm_finetune.py", "--config_path", f"{out}/config.yaml"],
                         cwd="/opt/VoxCPM", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "requires_grad" not in line and not line.rstrip().endswith(("True", "False")):
            print(line, end="", flush=True)
    rc = p.wait()
    vol.commit()
    if rc:
        raise RuntimeError(f"training exited with {rc}")
    return sorted(d for d in os.listdir(out) if d.startswith("step_"))


@app.function(image=image, gpu="L40S", volumes={V: vol}, timeout=1800)
def speak(run: str, ckpt: str, ref: str = ""):
    """ckpt='' = untrained model; ref = clip for the zero-shot baseline."""
    import io, soundfile as sf
    from voxcpm import VoxCPM

    kw = {"lora_weights_path": f"{V}/runs/{run}/{ckpt}"} if ckpt else {}
    m = VoxCPM.from_pretrained(f"{V}/VoxCPM2", load_denoiser=False, **kw)
    res = {}
    for k, t in LINES.items():
        for seed in (1, 2):
            wav = m.generate(text=t, seed=seed, **({"reference_wav_path": f"{V}/data/{ref}"} if ref else {}))
            b = io.BytesIO()
            sf.write(b, wav, m.tts_model.sample_rate, format="WAV")
            res[f"{k}_{seed}"] = b.getvalue()
    return ckpt or ("zeroshot" if ref else "base"), res


@app.local_entrypoint()
def main(run: str = "noref1", steps: int = 1000, lr: float = 2e-4, ref: str = "", data: str = "data"):
    import os

    cks = train.remote(run, steps, lr, data)
    print("checkpoints:", cks, flush=True)
    jobs = [(run, c, "") for c in cks if int(c.split("_")[1]) % 200 == 0 and int(c.split("_")[1]) > 0] + ([(run, "", ref)] if ref else [])
    for name, res in speak.starmap(jobs):
        d = f"samples/{run}/{name}"
        os.makedirs(d, exist_ok=True)
        for k, b in res.items():
            open(f"{d}/{k}.wav", "wb").write(b)
        print("saved", d, flush=True)
