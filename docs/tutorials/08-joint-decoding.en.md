# Step 8: Joint decoding, and a second recognizer when unsure

This step trades time for fewer errors. Both options are off by default.

```python
from blackbear_ice.api import BlackBearASR
from blackbear_ice.joint import Qwen3ASRHelper

asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr")

asr.transcribe("a.wav", joint=True)          # BlackBear-ASR alone
helper = Qwen3ASRHelper.from_pretrained()     # also downloads Qwen3-ASR-1.7B (about 4 GB, Apache 2.0)
asr.transcribe("a.wav", helper=helper)       # asks it only when unsure
```

```bash
python scripts/transcribe.py --joint a.wav
python scripts/transcribe.py --helper a.wav
```

## Why it helps

**`joint=True`:** Two parts of BlackBear-ASR can write text. The language model, Barbet, reads the whole sentence. The CTC head only follows the sound. Normally Barbet writes alone, one token at a time. With joint decoding, Barbet proposes several sentences, both parts score them, and the best total wins.

**`helper=`:** Barbet mishears some recordings completely. It shares one encoder with the CTC head, so both mishear them together, and no re-scoring can repair that. But Barbet usually knows: even its best sentence then gets a low score. Only in that case does the program ask another recognizer.

Why not ask every time? Where Barbet is sure, the other recognizer is often worse and would replace correct text with errors.

## Results

Error rate: characters wrong per 100. Lower is better.

| Recordings | Default | `joint=True` | `helper=` | Qwen3-ASR-1.7B alone |
|---|---:|---:|---:|---:|
| Read Mandarin (Common Voice 22 zh-TW test, 1,500 clips) | 8.94 | 6.68 | **3.51** | 3.96 |
| University lectures, Mandarin with English (ML2021 dev set, 189 clips) | 6.98 | **4.82** | 5.30 | 9.03 |

- For read Mandarin, 15% of the clips went to Qwen3-ASR.
- **For lectures or meetings that mix Mandarin and English, use `joint=True` without `helper`.** Qwen3-ASR is weaker on them, so when Barbet writes Latin letters, it has to be much less sure before the program asks. This threshold was set after looking at both sets.
- Recordings without speech are not affected. When the default mode answers `（沒有語音）` (no speech), both options keep that answer: nothing is re-scored and nobody is asked.
- The scoring weights were chosen on the Common Voice 22 zh-TW dev set, which does not overlap with the recordings in the table.

## See which segments came from the helper

```python
for s in asr.segments("lecture.wav", helper=helper):
    print(s["text"], s["doubt"], s["helped"])
```

- `doubt`: how unsure Barbet is about the segment. Above 0.2 counts as unsure; check these first.
- `helped`: whether the other recognizer wrote the segment.

## Use another recognizer

`helper` can be any function that takes 16 kHz int16 audio and returns text:

```python
def my_helper(wave):
    return other_recognizer(wave, 16000)

asr.transcribe("a.wav", helper=my_helper)
```

It only helps if its encoder is not the one in BlackBear-ASR.

## Limits

- Taiwanese Mandarin only (`language="zh"`), and not together with hotwords, a draft, JSON, a custom instruction or live captions.
- Slower than the default. On a CPU, `joint=True` took about 3 times as long; `helper=` adds the time and memory of the second model.
- The MLX decoder (`decoder="mlx"`) is not supported yet.
- Long recordings were not measured separately. They are cut into windows of at most 25 seconds first, and each window is decoded on its own.
