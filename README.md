# voice-lora

I fine-tuned a text-to-speech model on my own voice for $6.61.

It is a LoRA on [VoxCPM2](https://github.com/OpenBMB/VoxCPM), trained on about ten minutes of iPhone audio, on one L40S GPU at [Modal](https://modal.com). Once trained, it speaks any text in my voice, without needing a clip of me.

Full write-up with sound: [sankalpsingh.com/writing/voice-finetune](https://sankalpsingh.com/writing/voice-finetune)

## Listen

| | |
|---|---|
| My real voice | [my_voice.mp3](audio/my_voice.mp3) |
| Cloned voice | [cloned_voice.mp3](audio/cloned_voice.mp3) |
| Cloned voice, long | [agi_cloned.mp3](audio/agi_cloned.mp3) |
| The same line at each saved step | [200](audio/step200.mp3), [400](audio/step400.mp3), [600](audio/step600.mp3), [800](audio/step800.mp3), [1,000](audio/step1000.mp3), [1,200](audio/step1200.mp3) |

## Setup

| | |
|---|---|
| Base model | VoxCPM2, 2B parameters, all frozen |
| Adapters | LoRA on query, key, value and output in all 48 layers: 192 adapters, 18M parameters, 72 MB |
| Rank and alpha | 32 and 32 |
| Data | about 10 minutes in short clips, transcripts corrected by hand |
| Training | 1,200 steps, 16 clips per step, learning rate 2e-4, about 25 minutes |
| Cost | $6.61 for all three training runs |

## Results

| Step | Loss on held-back clips | Voice match |
|---|---|---|
| 200 | 0.934 | 0.55 |
| 400 | 0.927 | 0.62 |
| 600 | 0.924 | 0.61 |
| 800 | 0.970 | 0.62 |
| **1,000** | 0.973 | **0.64** |
| 1,200 | 0.986 | 0.63 |

My real clips score 0.62 against each other. I kept step 1,000. The first two runs also learned the background noise of my room, so the last run used cleaned clips.

Limits: each step was scored on six samples only, and the six held-back clips also helped choose the final step.

## Run it on your own voice

You need Python, ffmpeg and a Modal account. Log in with `modal token new`, which keeps the token outside this folder.

```bash
pip install modal numpy soundfile
modal volume create voice-lora
modal run fetch.py                                  # download VoxCPM2 to the volume
# put your recordings in mine/ as 48 kHz mono .wav
python cut.py                                       # cut at silences
modal run clips_tr.py                               # first draft of the transcripts
# write data/corrections.json (the format is in manifest.py)
python manifest.py                                  # train.jsonl and val.jsonl
modal run clean.py                                  # remove background noise
modal volume put voice-lora data/clean_up clean_up
modal run --detach train.py --run myvoice --steps 1200 --data clean_up
modal run evalv.py --run myvoice                    # score every saved step
modal run say.py --d say/demo --run myvoice         # speaks say/demo/script.txt
```

`app.py` holds the shared transcription image. `noise.py`, `noise_score.py` and `tune.py` are for checking noise and speaking settings.

## Not in this repo

My training recordings, their transcripts and the trained voice are private. `.gitignore` allows only the files listed in it.

Only clone a voice if that person said yes.

## Credit

[VoxCPM2](https://github.com/OpenBMB/VoxCPM) is by OpenBMB.
