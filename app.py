"""Voice LoRA on Modal: transcribe, train VoxCPM2 without reference clips, sample checkpoints."""
import modal

app = modal.App("voice-lora")
vol = modal.Volume.from_name("voice-lora", create_if_missing=True)
V = "/vol"
COMMIT = "300e426"

whisper_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .uv_pip_install("faster-whisper==1.1.1", "requests", "nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*")
    .env({
        "LD_LIBRARY_PATH": "/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:"
                           "/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib",
        "HF_HOME": f"{V}/hf",
    })
)

@app.function(image=whisper_image, gpu="L40S", volumes={V: vol}, timeout=900)
def transcribe(name: str):
    from faster_whisper import WhisperModel

    m = WhisperModel("large-v3", device="cuda", compute_type="float16")
    segs, info = m.transcribe(
        f"{V}/mine/{name}", word_timestamps=True, beam_size=5, condition_on_previous_text=False,
        initial_prompt="Um, so, uh, like, you know, I mean, hmm, okay, so, um, yeah.",
    )
    words = [
        {"w": w.word, "s": round(float(w.start), 3), "e": round(float(w.end), 3), "p": round(float(w.probability), 3)}
        for s in segs for w in s.words
    ]
    return {"name": name, "lang": info.language, "lang_p": float(info.language_probability), "words": words}


@app.local_entrypoint()
def prep():
    import json, os

    os.makedirs("data", exist_ok=True)
    names = sorted(f for f in os.listdir("mine") if f.lower().endswith((".m4a", ".wav", ".qta")))
    for r in transcribe.map(names):
        json.dump(r, open(f"data/{r['name']}.json", "w"), ensure_ascii=False)
        print(r["name"], r["lang"], round(r["lang_p"], 2), len(r["words"]), "words", flush=True)
