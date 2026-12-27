# I fine-tuned a voice model on my own voice for $6.61

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/waves-dark.svg">
  <img src="images/waves-light.svg" width="100%" alt="Waveforms of the same sentence, once in my real voice in red and once in the cloned voice in blue">
</picture>

The same sentence, said by me and by the model. The model gets only the text, never a clip of me.

**Listen to other lines:** [my real voice](audio/my_voice.mp3) · [cloned voice](audio/cloned_voice.mp3) · [a longer script I never recorded](audio/agi_cloned.mp3)

The full story, with sound and live graphs, is on [my website](https://sankalpsingh.com/writing/voice-finetune).

## The data

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/clips-dark.svg">
  <img src="images/clips-light.svg" width="100%" alt="Four recordings cut into 62 clips: 1.8, 2.2, 3.6 and 3.0 minutes">
</picture>

I talked into my iPhone four times and cut the audio at the pauses. That gave 62 clips, about ten minutes in total. Whisper wrote the first transcripts and I corrected them by hand.

## The model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/layers-dark.svg">
  <img src="images/layers-light.svg" width="100%" alt="48 frozen layers in three stacks of 28, 8 and 12, with four trained adapters in every layer">
</picture>

The base is [VoxCPM2](https://github.com/OpenBMB/VoxCPM), an open model with 2 billion parameters. Each blue bar is a layer I left frozen. Each red dot is a LoRA adapter I trained, 192 in total.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/adapter-dark.svg">
  <img src="images/adapter-light.svg" width="100%" alt="Animated diagram: the input goes through the frozen matrix W, and also through the small matrices A and B. The two results are added.">
</picture>

Inside one adapter, A squeezes the signal down to 32 numbers and B expands it again. The result is added to the frozen output. All the adapters together are 18 million numbers in a 72 MB file.

## The training

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/training-dark.svg">
  <img src="images/training-light.svg" width="100%" alt="Loss on unheard clips falls to 0.924 at step 600, then rises to 0.986. Training loss falls to about 0.79. Voice match rises from 0.55 to a best of 0.64 at step 1,000. My real clips score 0.62.">
</picture>

One run is 1,200 steps, about 25 minutes on one L40S GPU. After step 600 the loss on unheard clips goes up, a sign of memorising, but the voice match is best at step 1,000. That is the version I kept.

**Hear it learn the same line:** [step 200](audio/step200.mp3) · [400](audio/step400.mp3) · [600](audio/step600.mp3) · [800](audio/step800.mp3) · [1,000](audio/step1000.mp3) · [1,200](audio/step1200.mp3)

These scores come from six samples per step, so small differences don't mean much.

## The noise problem

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/noise-dark.svg">
  <img src="images/noise-light.svg" width="100%" alt="Background noise in one test line. Runs 1 and 2 get noisier during training, up to about minus 16 dB. Run 3, trained on cleaned clips, stays between minus 35 and minus 41 dB.">
</picture>

One test line kept coming out noisy, and more audio didn't fix it. Two of my recordings had background noise, and the model had learned it as part of my voice. I cleaned the clips and trained again with the same settings.

**Before cleaning**

<img src="images/sound-noisy.png" width="100%" alt="Spectrogram of the noisy version: a grey haze of noise fills the gaps between words">

**After cleaning**

<img src="images/sound-clean.png" width="100%" alt="Spectrogram of the cleaned version: much less haze between words">

## Train it on your own voice

You need Python, ffmpeg and a [Modal](https://modal.com) account. Log in with `modal token new`.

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

`python figures.py` redraws the graphs from the numbers in `results/`.

My recordings, transcripts and the trained voice are not in this repo. Only clone a voice if that person said yes.
