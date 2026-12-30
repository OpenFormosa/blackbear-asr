# Step 5: Fine-tune on your own recordings

Goal: adapt the model to your domain (an accent, a microphone, a set of terms) with your own recordings and transcripts.
The whole workflow is three commands: **prepare the data → train → evaluate**. Every command below was run in the test that follows, except those in the LoRA section.

> 中文版：[05-finetune.md](05-finetune.md)

## The result first: one test run

We took 3,000 clips (about 2.5 hours) from the public Common Voice Taiwanese Mandarin (zh-TW, CC0) train split and trained the acoustic part for 2 epochs:

| | Before | After |
|---|---:|---:|
| Development set, speakers held out (229 clips) | 5.21% | **4.66%** |
| Common Voice test subset used in the README (first 200 clips, not trained on) | 8.45% | **7.16%** |
| 5 s of silence | （沒有語音） | （沒有語音） |

- Numbers are error rates (lower is better), scored as in the README (`src/blackbear_ice/evaluation/scoring.py`).
- Training plus evaluation took about 7 minutes; peak GPU memory was 14.8 GB.
- General data did not get worse here, but training and test data come from the same recording setting. In another domain, always run the regression check in section 6.

## What you need

| Item | Requirement |
|---|---|
| GPU | NVIDIA GPU. Acoustic part only: 16 GB or more (12 GB with `--max-batch-seconds 60`); language model too: 32 GB or more (measured table in section 4) |
| Data | At least a few hundred clips, 1 hour or more, of recordings with correct transcripts; 1 to 30 s per clip |
| Environment | Install as in [step 1](01-install.en.md), then `pip install -e ".[finetune,eval]"` |
| Disk | About 5 GB for the output folder |

Training on a Mac is not supported yet: the training code is only tested on NVIDIA GPUs. A fine-tuned model runs on a Mac (section 5).

## 0. Do you need fine-tuning?

Try hotwords first ([step 3](03-instructions.en.md)). If only names and terms come out wrong, hotwords are usually enough.
Fine-tune when:

- the recording setting is unusual: telephone, two-way radio, a noisy factory;
- the accent or vocabulary is far from everyday speech;
- you have at least an hour of good recordings with transcripts.

## 1. Prepare the data

`scripts/finetune.py` reads jsonl, one clip per line:

```json
{"audio": "/data/clips/0001.wav", "text": "請幫我轉接到客服中心。", "language": "zh"}
{"audio": "/data/clips/0002.wav", "text": "今仔日天氣真好。", "language": "nan"}
```

- `audio`: absolute path, or relative to the jsonl file. wav, flac and mp3 work at any sample rate (resampled to 16 kHz).
- `text`: exactly what the model should write, punctuation included.
- `language`: `zh`, `nan`, `auto`, `hak`, `en` or `ja`.
- `instruction` (optional): train this row with a specific instruction.

`scripts/prepare_manifest.py` writes these files for you and stops problems that would end training halfway. Two kinds of input:

**A. A folder of audio files, each with a `.txt` transcript of the same name**

```bash
python scripts/prepare_manifest.py --folder my_clips/ --language zh --out data/
```

Add `--speaker-from-folder` when the sub-folder name is the speaker (`my_clips/speaker_a/0001.wav`).

**B. A table (TSV or CSV), one row per clip.** For example Common Voice zh-TW from [commonvoice.mozilla.org](https://commonvoice.mozilla.org/zh-TW/datasets):

```bash
python scripts/prepare_manifest.py --table cv/zh-TW/train.tsv --audio-root cv/zh-TW/clips \
    --audio-col path --text-col sentence --speaker-col client_id \
    --language zh --out data/ --limit 3000
```

```text
train.jsonl: 2771 clips, 2.55 h
dev.jsonl:   229 clips, 0.19 h  (held out by speaker)
wrote data/train.jsonl and data/dev.jsonl
```

What it does:

- **Checks every clip**: the file exists and can be read, it lasts 1 to 30 s, the transcript is not empty, the clip is not listed twice. Dropped clips are counted by reason on the `dropped:` line.
- **Holds out a development set by speaker**: no speaker is in both files. Otherwise the model has already heard the voice and the development score looks better than it is. Without speakers it samples clips at random.
- The development set is 5% of the clips, at most 200 (`--dev-fraction`, `--max-dev`). The test above used an earlier split rule, hence 229 clips; the current version stays within the limit.

Checklist: the transcripts really match the audio (wrong transcripts are the most common reason fine-tuning fails); you have the right to train on the recordings; recordings longer than 30 s are cut first (automatic segmentation: [issue #5](https://github.com/OpenFormosa/blackbear-asr/issues/5)).

## 2. Measure the model before fine-tuning

```bash
python scripts/evaluate.py --model OpenFormosa/blackbear-asr --manifest data/dev.jsonl --out runs/dev-before.jsonl
```

```text
zh: error rate 5.21% on 229 clips
```

`--out` writes the reference and the output of every clip, so you can read where the model goes wrong.

## 3. Train

First run 30 steps to check the setup and memory (about a minute):

```bash
python scripts/finetune.py --model OpenFormosa/blackbear-asr \
    --train data/train.jsonl --dev data/dev.jsonl --out runs/smoke \
    --max-steps 30 --max-dev 50
```

Then the real run:

```bash
python scripts/finetune.py --model OpenFormosa/blackbear-asr \
    --train data/train.jsonl --dev data/dev.jsonl --out runs/my-blackbear-asr \
    --train-part acoustic --epochs 2 --eval-every 100
```

```text
{'encoder': 198330182, 'new': 32316980, 'lm': 0} trainable parameters
2771 clips, 2.54 h; 79 steps per epoch, 158 steps
step 0: dev error rate 4.72% (200 clips, before fine-tuning)
step 20/158 loss 1.0344 ctc 0.8332 ar 0.1536 93s
...
step 100: dev error rate 4.03% (200 clips)
  best so far, saved to runs/my-blackbear-asr
step 158: dev error rate 4.17% (200 clips)
peak GPU memory 14.8 GB
done: 158 steps in 392s; best dev error rate 4.03% (before fine-tuning 4.72%), model in runs/my-blackbear-asr
```

- `step 0` scores the development set before training, as the baseline.
- `ar` is the loss of the language model writing the answer; `ctc` is the loss of the acoustic encoder recognising characters on its own. Both should go down.
- The development set is scored every `--eval-every` steps, and **the model is saved only when the score is a new best**. Here step 100 was best and step 158 worse, so the folder holds step 100.
- During training only the first `--max-dev` clips (200) are scored, so 4.72% here and 5.21% from `evaluate.py` on all 229 clips are different sets. Compare before and after with `evaluate.py`.

The loss is the same as in the last training stage: language-model cross-entropy + 0.3 CTC + 0.1 anchor CTC.

## 4. What to train and which settings to change

| `--train-part` | Trains | Trainable parameters | Peak GPU memory (measured) | For |
|---|---|---:|---:|---|
| `acoustic` (default) | encoder, bridge, acoustic heads; language model frozen | 230 M | 14.8 GB (11.0 GB with `--max-batch-seconds 60`) | new accent, microphone, noise |
| `all` | plus every language-model weight | 1.35 B | 27.6 GB | new vocabulary, new output format |
| `lora` | small matrices next to the linear layers (LoRA); every original weight frozen | 18.8 M (default settings) | not measured yet | a very small output, several fine-tunings of one model |

Memory was measured on Common Voice (mostly 3 to 6 s clips); longer clips need somewhat more.
Why acoustic by default: the model's weak point is listening (noise, accents), not writing, and a frozen language model keeps what it already does well (punctuation, following instructions). In acoustic mode the language-model file is copied unchanged.

| Setting | Default | When to change it |
|---|---|---|
| `--epochs` | 3 | 3 to 5 for less than an hour of data; 1 for more than 10 hours. A rising development score means over-fitting: train less |
| `--max-batch-seconds` | 120 | total audio seconds per step; lower it when memory runs out (60 saves about 4 GB) |
| `--lr-encoder` | 1.5e-5 | acoustic encoder; double it if nothing moves, halve it if scores get worse |
| `--lr-new` | 5e-5 | bridge and acoustic heads |
| `--lr-lm` | 2.5e-6 | language model, `--train-part all` only; kept small so the model does not forget |
| `--eval-every` | 200 | lower it for small data so the best version is not missed |
| `--max-dev` | 200 | development clips per evaluation; 200 take about a minute |
| `--max-steps` | none | stop after a few steps to check the setup |

The default learning rates are those of the last training rounds; they warm up over the first 3% of steps and then decay to 10%.

### Fine-tune with LoRA

```bash
python scripts/finetune.py --model OpenFormosa/blackbear-asr \
    --train data/train.jsonl --dev data/dev.jsonl --out runs/my-lora \
    --train-part lora --lora-rank 16 --lora-alpha 32 --epochs 2 --eval-every 100
```

The output folder holds two files: `lora.safetensors` (about 75 MB with the default settings) and `lora_config.json`, which names the base model. Loading reads the base model and adds the LoRA update to its weights, so transcription is as fast as before. `transcribe.py` and `evaluate.py` take this folder directly:

```bash
python scripts/transcribe.py --model runs/my-lora test.wav
python scripts/evaluate.py --model runs/my-lora --manifest data/dev.jsonl
```

| Setting | Default | Meaning |
|---|---|---|
| `--lora-rank` | 16 | size of the matrices; a larger rank can learn more and has proportionally more parameters |
| `--lora-alpha` | 32 | the update is multiplied by alpha / rank |
| `--lora-targets` | `encoder,bridge,lm-attention,lm-mlp` | comma separated layers: acoustic encoder, bridge, attention and MLP of the language model. For an accent or a microphone, try `encoder,bridge` first |
| `--lora-dropout` | 0.05 | used in training only |
| `--lr-lora` | 1e-4 | a common starting value, not tuned on this model yet |

- The Mamba layers of the language model and the CTC heads get no LoRA.
- The commands in this section were not part of the GPU test on this page. So far they were only checked on a CPU with the released weights (one training step, save, load, transcribe, evaluate); merging was only run on a tiny test model. GPU memory and error rates have not been measured yet. LoRA saves gradients and optimizer state; the activations of long clips and large batches take as much memory as before.
- When the base model is a local folder, `lora_config.json` stores its absolute path. Edit `base_model` before you move the base model or share the LoRA folder.
- Load only LoRA folders you trust: `lora_config.json` decides which base model is loaded, and code in the base model folder is executed.

Merge when you need a full model folder (no separate base model, `--decoder mlx` on a Mac, or further fine-tuning from this version):

```bash
python scripts/merge_lora.py runs/my-lora --out runs/my-lora-merged
```

## 5. Use the fine-tuned model

The output folder has the release layout (for LoRA, see the previous section):

```python
from blackbear_ice.api import BlackBearASR

asr = BlackBearASR.from_pretrained("runs/my-blackbear-asr")
print(asr.transcribe("test.wav"))
```

```bash
python scripts/transcribe.py --model runs/my-blackbear-asr test.wav
```

On an Apple Silicon Mac, copy the folder over and use MLX ([step 6](06-apple-silicon.md)): `BlackBearASR.from_pretrained("runs/my-blackbear-asr", decoder="mlx")`.

## 6. Check that nothing got worse

```bash
python scripts/evaluate.py --model runs/my-blackbear-asr --manifest data/dev.jsonl          # your data: better
python scripts/evaluate.py --model OpenFormosa/blackbear-asr --manifest data/general.jsonl  # general data, before
python scripts/evaluate.py --model runs/my-blackbear-asr   --manifest data/general.jsonl    # general data, after: not worse
python -c "import numpy, soundfile; soundfile.write('silence.wav', numpy.zeros(80000), 16000)"
python scripts/transcribe.py --model runs/my-blackbear-asr silence.wav                     # still （沒有語音）
```

If general data gets much worse: fewer epochs, lower learning rates, or mix some general data into training.

## FAQ

- **Out of memory**: lower `--max-batch-seconds` (e.g. 60), or go back to `--train-part acoustic`. A batch that runs out of memory is first split in halves (the gradients are summed, so the step is the same); only a single clip that still does not fit is skipped. The log counts split and skipped batches, and `--max-skip-rate` stops a run that skips too many.
- **Long runs**: `--check-pairs 20` (the default) transcribes 20 training clips with the starting model before training and stops if most do not match their transcript, the usual sign of rows shifted against the audio. `--workers 8 --wave-cache DIR` reads the audio in parallel and keeps it for the next run; `--save-every N` keeps the latest state in `OUT/last` and `--resume` continues from it.
- **The error rate does not move**: check that transcripts match the audio and `language` is right; read the `evaluate.py --out` file clip by clip.
- **The development score falls, then rises**: over-fitting. The best version is already kept; train fewer epochs next time.
- **Several GPUs**: this script uses one. See `src/blackbear_ice/training/twtrain.py` for multi-GPU training.
- **LoRA**: add `--train-part lora`, see [section 4](#fine-tune-with-lora).
- **Sharing your model**: the model is Apache 2.0, so you may upload a fine-tuned version to Hugging Face. Describe the data you used in the model card and make sure you may share it.

## No suitable GPU?

Training the acoustic part needs an NVIDIA GPU with 16 GB or more; training the language model too needs 32 GB or more. If you do not have one, or want to serve your fine-tuned model, you can work with [ZaoSeq Technologies](https://zaoseq.com/). ZaoSeq donates the GPU behind the BlackBear-ASR online demo and offers GPU compute plus fine-tuning and deployment partnerships. Please contact ZaoSeq directly for terms and pricing.

Back to [README](../../README.en.md)
