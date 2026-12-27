"""Clip texts = prompted Whisper pass + hand corrections. Writes data/train.jsonl and data/val.jsonl (no ref_audio)."""
import json
T = {k[:-4]: v[1] for k, v in json.load(open("data/clip_text.json")).items()}
# Your own corrections, kept out of git: {"fix": {"r1_002": "exact words"}, "drop": ["r2_024"], "val": ["r1_010"]}
C = json.load(open("data/corrections.json"))
FIX, DROP, VAL = C["fix"], set(C["drop"]), set(C["val"])  # drop = unclear audio, val = held-back clips
D = {m["clip"][:-4]: m["duration"] for m in json.load(open("data/clips.json"))}
assert set(FIX) <= set(D) and VAL | DROP <= set(D)
tot = {"train": 0, "val": 0}; f = {k: open(f"data/{k}.jsonl", "w") for k in tot}; c = dict(tot)
for k in D:
    if k in DROP: continue
    s = "val" if k in VAL else "train"
    f[s].write(json.dumps({"audio": f"clips/{k}.wav", "text": FIX.get(k, T[k]).strip(), "duration": D[k]}, ensure_ascii=False) + "\n")
    tot[s] += D[k] / 60; c[s] += 1
print(c, {k: round(v, 2) for k, v in tot.items()}, "minutes")
