"""Cut mine/*.wav at real silences into ~3-13 s clips (chosen by dynamic programming: prefer long pauses, ~8 s clips)."""
import json, os, shutil
import numpy as np, soundfile as sf

SR, HOP = 48000, 480
shutil.rmtree("data/clips", ignore_errors=True); os.makedirs("data/clips")  # our own generated folder
meta = []
for fi, name in enumerate(sorted(f for f in os.listdir("mine") if f.endswith(".wav")), 1):
    x, sr = sf.read(f"mine/{name}", dtype="float32"); assert sr == SR
    n = len(x) // HOP
    db = 20 * np.log10(np.sqrt((x[:n * HOP].reshape(n, HOP) ** 2).mean(1)) + 1e-7)
    db = np.convolve(db, np.ones(3) / 3, "same")
    thr = np.percentile(db, 90) - 24
    q = db < thr
    pauses, i = [], 0
    while i < n:
        if q[i]:
            j = i
            while j < n and q[j]: j += 1
            if j - i >= 14: pauses.append((i / 100, j / 100))
            i = j
        else: i += 1
    if not pauses or pauses[0][0] > 0.02: pauses.insert(0, (0, 0))
    if pauses[-1][1] < n / 100 - 0.02: pauses.append((n / 100, n / 100))
    best, back = [0.0] + [1e9] * (len(pauses) - 1), [0] * len(pauses)
    for b in range(1, len(pauses)):
        for a in range(b):
            d = pauses[b][0] - pauses[a][1]
            if d > 16 and b - a > 1: continue
            c = best[a] + ((d - 8) / 4) ** 2 + (0 if d >= 3 else 6) + 1.2 / (0.1 + min(pauses[b][1] - pauses[b][0], 0.7))
            if c < best[b]: best[b], back[b] = c, a
    b, spans = len(pauses) - 1, []
    while b: spans.append((back[b], b)); b = back[b]
    for a, b in reversed(spans):
        s = max(pauses[a][1] - min(0.12, (pauses[a][1] - pauses[a][0]) / 2), 0)
        e = pauses[b][0] + min(0.2, (pauses[b][1] - pauses[b][0]) / 2)
        y = x[int(s * SR):int(e * SR)].copy()
        if len(y) < 1.5 * SR: continue
        loud = np.sqrt(np.mean(y[np.abs(y) > 0.02 * np.abs(y).max()] ** 2))
        y *= min(10 ** (-21 / 20) / loud, 0.97 / np.abs(y).max())
        k = int(0.01 * SR); y[:k] *= np.linspace(0, 1, k); y[-k:] *= np.linspace(1, 0, k)
        clip = f"r{fi}_{len(meta):03d}.wav"
        sf.write(f"data/clips/{clip}", y, SR, subtype="PCM_16")
        meta.append(dict(clip=clip, start=round(s, 2), duration=round(len(y) / SR, 2)))
    print(name, "pauses", len(pauses), "clips", len(spans))
json.dump(meta, open("data/clips.json", "w"), indent=1)
D = [m["duration"] for m in meta]
print(len(D), "clips", round(sum(D) / 60, 2), "min; min/median/max", min(D), np.median(D), max(D))
