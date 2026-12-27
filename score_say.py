"""Score samples: voiceprint match (ECAPA) to held-back real clips, word error rate (Whisper), speed, pitch."""
import modal
app = modal.App("voice-lora-score")
vol = modal.Volume.from_name("voice-lora")
img = (modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg", "libsndfile1")
       .uv_pip_install("torch==2.6.0", "torchaudio==2.6.0", "speechbrain==1.0.3", "faster-whisper==1.1.1", "jiwer", "librosa", "requests",
                       "huggingface_hub<0.30", "nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*")
       .env({"LD_LIBRARY_PATH": "/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib"}))

@app.function(image=img, gpu="L40S", timeout=900)
def score(files: dict, texts: dict):
    import io, re, librosa, numpy as np, torch, jiwer
    from speechbrain.inference.speaker import EncoderClassifier
    from faster_whisper import WhisperModel
    enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": "cuda"})
    asr = WhisperModel("large-v3", device="cuda", compute_type="float16")
    norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()
    emb, out = {}, {}
    for k, b in files.items():
        y, _ = librosa.load(io.BytesIO(b), sr=16000)
        yt, _ = librosa.effects.trim(y, top_db=35)
        e = enc.encode_batch(torch.tensor(yt)[None].cuda()).squeeze().cpu().numpy(); emb[k] = e / np.linalg.norm(e)
        f0, v, _ = librosa.pyin(yt, fmin=60, fmax=400, sr=16000)
        f = f0[v & ~np.isnan(f0)]
        s, _ = asr.transcribe(io.BytesIO(b), language="en", beam_size=5); h = " ".join(x.text.strip() for x in s)
        r = texts[k]
        out[k] = dict(sec=round(len(yt) / 16000, 2), wps=round(len(r.split()) / (len(yt) / 16000), 2), f0=round(float(np.median(f)), 1),
                      f0_sd_st=round(float(np.std(12 * np.log2(f / np.median(f)))), 2), wer=round(jiwer.wer(norm(r), norm(h)), 3), heard=h)
    real = [k for k in files if k.startswith("real/")]
    for k in files:
        out[k]["sim"] = round(float(np.mean([emb[k] @ emb[r] for r in real if r != k])), 3)
    return out

@app.local_entrypoint()
def main(d: str):
    import json, glob, os
    P = [p.strip() for p in open(f"{d}/script.txt").read().split("\n\n") if p.strip()]
    files, texts = {}, {}
    for l in open("data/clean_up/val.jsonl"):
        r = json.loads(l); k = "real/" + r["audio"].split("/")[1][:-4]; files[k] = open("data/clean_up/" + r["audio"], "rb").read(); texts[k] = r["text"]
    for p in sorted(glob.glob(f"{d}/takes/*.wav")):
        k = os.path.basename(p)[:-4]; files[k] = open(p, "rb").read(); texts[k] = P[int(k[1:3])]
    out = score.remote(files, texts); json.dump(out, open(f"{d}/scores.json", "w"), indent=1)
