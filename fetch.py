"""CPU only: build the training image and store VoxCPM2 in the Modal volume."""
import modal

app = modal.App("voice-lora-fetch")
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

@app.function(image=image, volumes={V: vol}, timeout=1800, cpu=4)
def fetch_model():
    import os
    from huggingface_hub import snapshot_download

    p = snapshot_download("openbmb/VoxCPM2", local_dir=f"{V}/VoxCPM2")
    vol.commit()
    import voxcpm, torch
    print("voxcpm imports ok, torch", torch.__version__)
    print({f: os.path.getsize(f"{p}/{f}") for f in os.listdir(p) if os.path.isfile(f"{p}/{f}")})
