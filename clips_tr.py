"""Transcribe every clip twice (plain and prompted) as a first draft of its text."""
import modal
app = modal.App("voice-lora-clips")
from app import whisper_image, vol, V
@app.function(image=whisper_image.add_local_python_source("app"), gpu="L40S", volumes={V: vol}, timeout=900)
def tr(clips: dict):
    import io
    from faster_whisper import WhisperModel
    m = WhisperModel("large-v3", device="cuda", compute_type="float16")
    out = {}
    for k, b in clips.items():
        r = []
        for prompt in (None, "Okay, so, um, I was, uh, like, you know, talking about AI and GPUs."):
            s, _ = m.transcribe(io.BytesIO(b), language="en", beam_size=5, condition_on_previous_text=False, initial_prompt=prompt)
            s = list(s); r.append(" ".join(x.text.strip() for x in s))
        out[k] = r
    return out
@app.local_entrypoint()
def go():
    import json, os
    c = {f: open(f"data/clips/{f}", "rb").read() for f in sorted(os.listdir("data/clips"))}
    p = "data/clip_text.json"; old = json.load(open(p)) if os.path.exists(p) else {}; c = {k: v for k, v in c.items() if k not in old}
    out = tr.remote(c); json.dump({**old, **out}, open("data/clip_text.json", "w"), indent=1, ensure_ascii=False)
    D = {m["clip"]: m["duration"] for m in json.load(open("data/clips.json"))}
    for k, (a, b) in out.items(): print(k[:-4], D[k], "|", a, "" if a == b else "\n      ALT " + b)
