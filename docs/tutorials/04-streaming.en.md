# Step 4: Live captions

**Goal:** Display text while audio is playing or being recorded.

## How it works

The acoustic encoder processes 640 milliseconds at a time without looking ahead. It computes the same features for the audio so far whether the recording is still in progress or has already ended. Every 640 milliseconds, the model writes what it has heard so far.

Text that starts the same way in two consecutive results is **committed** and no longer changes while recording. The rest stays provisional and can update at any time. The comparison ignores punctuation, whitespace, and full-width versus half-width forms, so changing an earlier comma to a period doesn't stall the captions.

At the end of the recording, the model runs a regular transcription of the whole clip for the final result. It can differ slightly from the committed text, for example by adding punctuation or correcting a character.

## 1. Simulate live captions from a file

```bash
python scripts/transcribe.py --stream lecture.wav
```

```python
for event in asr.stream("lecture.wav"):
    if event["final"] is not None:
        print("完成：", event["final"])
    else:
        print("確定：", event["committed"], "｜暫定：", event["partial"])
```

Each event has three fields:

| Field | Meaning |
|---|---|
| `committed` | Confirmed text that won't change while the recording continues |
| `partial` | The model's full current guess, which may change |
| `final` | The result of re-transcribing the whole recording; provided only in the last event |

For display, use the normal text color for committed text and a lighter color for provisional text.

## 2. Connect a microphone

`stream()` can also take a continuous sequence of audio chunks. Each chunk is a 16 kHz `int16` array and can be any length.

```python
import queue, numpy as np, sounddevice as sd   # pip install sounddevice

q = queue.Queue()
def callback(indata, frames, time, status):
    q.put((indata[:, 0] * 32767).astype(np.int16))

def chunks():
    with sd.InputStream(samplerate=16000, channels=1, dtype="float32", callback=callback, blocksize=1600):
        while True:                 # 按 Ctrl+C 結束
            yield q.get()

for event in asr.stream(None, chunks=chunks()):
    print("\r" + event["committed"] + "｜" + event["partial"], end="", flush=True)
```

The microphone example uses `sounddevice`. Press Ctrl+C to stop it.

## 3. Accuracy, latency, and processing cost

On 100 recordings from the Common Voice zh-TW development set:

| Full-recording error rate | Live caption error rate | Average delay for committed text |
|---:|---:|---:|
| 3.64% | 6.52% | 1.28 seconds |

Live captions have a higher error rate because the model has to start writing before the speaker finishes the sentence.

**Processing cost:** Each 640-millisecond chunk is encoded once. Because the acoustic encoder doesn't look ahead, it can reuse its earlier state and process only the newly arrived audio (#22). The model also continues the provisional output from the committed text, generating only the part that hasn't been committed. Encoding time per update therefore doesn't grow with the recording length. The decoder also keeps its state over the audio it has already read (#35): each update reads only the new audio, then writes the provisional output on a throwaway branch of that state. The only part that still grows is the committed text, which is read again after the audio at every update.

- Run `python scripts/bench_stream.py lecture.wav` to measure the time per update on your own machine and compare it with the previous approach.
- `stream(..., incremental=False)` restores the previous approach: at each update, it re-encodes all the audio so far and rewrites the entire provisional result from scratch.
- `stream(..., decoder_cache=False)` turns off only the decoder cache, so the decoder reads all the audio again at each update.
- The error rates and delay in the table above were measured with the previous approach.
- `encoder="mlx"` (Apple Silicon) currently still uses the previous approach. `decoder="mlx"` has no decoder cache yet and reads all the audio again at each update.
- A GPU makes real-time captions easier to achieve; CPUs usually can't keep up.

**Very short recordings:** For clips only one or two seconds long, the provisional caption may contain spurious English before the model has heard much speech. When `language` is `zh`, `nan`, or `hak`, `stream()` treats provisional output with no Han characters as empty, so it can't be committed. Sentences that mix in English aren't affected as long as they contain Han characters.

Next: [Step 5: Fine-tune on your own recordings](05-finetune.en.md)
