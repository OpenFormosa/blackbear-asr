# Step 2: Transcribe your first recording

**Goal:** Turn one recording in Mandarin and one in Taiwanese Hokkien (Taiwanese) into text.

## 1. Prepare your recordings

Common formats such as WAV and FLAC work. MP3 also works if your system's libsndfile supports it. The input can have any sample rate; the program automatically converts it to 16 kHz mono audio.

The model was trained on clips of 30 seconds or less. For recordings longer than 30 seconds, the program splits the audio at pauses into segments of up to 25 seconds and then transcribes them (see below).

## 2. Use the command line

```bash
python scripts/transcribe.py meeting.wav                  # 臺灣國語
python scripts/transcribe.py --language nan drama.wav     # 臺語 → 中文字幕
python scripts/transcribe.py a.wav b.wav c.wav            # 多個檔案，每行輸出一個 JSON
```

These examples transcribe Taiwanese Mandarin, produce Mandarin Chinese subtitles from Taiwanese speech, and process multiple files with one JSON object per output line, respectively.

## 3. Use Python

```python
from blackbear_ice.api import BlackBearASR

asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr")

print(asr.transcribe("meeting.wav"))                    # 國語，含標點
print(asr.transcribe("drama.wav", language="nan"))      # 臺語 → 中文字幕
print(asr.transcribe("unknown.wav", language="auto"))   # 不確定是國語還是臺語
```

The first call transcribes Mandarin with punctuation. The last lets the model choose when you don't know whether the recording is in Mandarin or Taiwanese.

You can pass an audio array directly, for example from a microphone or another program, but you need to supply its sample rate:

```python
import soundfile as sf
wave, sr = sf.read("meeting.wav")
print(asr.transcribe(wave, sample_rate=sr))
```

## 4. Choose a `language` value

| Value | When to use it | Output |
|---|---|---|
| `zh` (default) | Taiwanese Mandarin, possibly with some English words | Mandarin transcript |
| `nan` | Taiwanese | Chinese subtitles (Mandarin text, not Taiwanese written in Han characters) |
| `auto` | The language is unknown, or the audio mixes Mandarin and Taiwanese | The model decides |
| `hak`, `en`, `ja` | Experimental | Lower accuracy; see the model card's limitations |

**Why specify the language:** A language hint tells the model how to write the output. You can leave it unspecified, but accuracy is usually a little lower.

## 5. Recordings with no speech

If no one is speaking (for example, if the recording only contains air-conditioning or traffic noise), the model returns `（沒有語音）` (“no speech”). This is intentional: the model is trained to report that there is no speech rather than make up a transcript.

## 6. Handle long recordings

Pass the recording to `transcribe()` as usual. When it's longer than 30 seconds, the program splits it at pauses into segments of up to 25 seconds, transcribes each segment, and joins the results. Segments with no speech are skipped.

```python
print(asr.transcribe("lecture.wav"))                    # 整場的文字
for s in asr.segments("lecture.wav"):                   # 每一段和它的時間
    print(f"{s['start']:.1f}–{s['end']:.1f} 秒：{s['text']}")
```

The first call prints the full transcript; `segments()` gives you each segment with its start and end times.

**How splitting works:** Between seconds 10 and 25 of each segment, the program finds the quietest 300-millisecond interval to split on. It leaves an extra 0.2 seconds on each side to avoid cutting off a word. No separate voice activity detection (VAD) package is required. If you need finer control, such as transcribing only the parts with speech, split the audio with your own VAD and pass each segment to `transcribe()`.

## 7. Quiet recordings made from a distance

A phone recording a lecture from a seat may capture speech at a low volume with relatively loud background noise. You can normalize the audio volume first (requires [ffmpeg](https://ffmpeg.org)):

```python
asr.transcribe("class.wav", normalize=True)
```

```bash
python scripts/transcribe.py --normalize --segments class.wav
```

One user compared several preprocessing methods on a 26-minute classroom recording. Volume normalization alone gave the best results. Adding noise reduction made them slightly worse, possibly because it also removed consonants spoken at a distance. Separating the voice with Demucs didn't help and produced the most repeated segments.

Close-miked recordings don't need this step. The release evaluations didn't use it either, so it's off by default.

The biggest improvement comes from how you record: put your phone on the lectern or near the speaker, and ask people to come closer to the microphone when taking questions.

Next: [Step 3: Control the output with instructions](03-instructions.en.md) (in Traditional Chinese)
