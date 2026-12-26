<p align="center"><img src="assets/banner.png" alt="BlackBear-ASR" width="100%"></p>

# BlackBear-ASR

BlackBear-ASR is an open speech recognition model for Taiwanese Mandarin and Taiwanese. It writes captions while you speak and follows plain-text instructions. Among 12 systems compared on the same recordings, it is the only one in the top three for both languages.

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0b6b50?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="https://huggingface.co/OpenFormosa/blackbear-asr"><img src="https://img.shields.io/badge/Hugging%20Face-model-154f83?style=flat-square" alt="Hugging Face"></a>
  <a href="https://huggingface.co/spaces/voidful/blackbear-asr-demo"><img src="https://img.shields.io/badge/demo-try%20it-c64332?style=flat-square" alt="Demo"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-64584c?style=flat-square" alt="Python 3.12 or later">
  <a href="https://discord.gg/N4YnrjjcW7"><img src="https://img.shields.io/badge/Discord-join-17120d?style=flat-square" alt="Discord"></a>
</p>

<p align="center"><a href="README.md">繁體中文</a> · <b>English</b></p>

<p align="center">
  <a href="https://huggingface.co/spaces/voidful/blackbear-asr-demo">Demo</a> · <a href="https://huggingface.co/OpenFormosa/blackbear-asr">Model</a> · <a href="docs/">Docs</a> · <a href="https://openformosa.com/community/">Community</a>
</p>

## Why

People in Taiwan often mix Mandarin, Taiwanese and English in one sentence. Models that are strong on Mandarin rarely understand Taiwanese, and Taiwanese-only models slip on Mandarin and English words. BlackBear-ASR handles both languages in one model and lets its language model follow instructions, so hotwords, draft correction and questions need no extra model. The Formosan black bear is endemic to Taiwan; the white V on its chest is its mark.

## Quick start

1. Install:

   ```bash
   git clone https://github.com/OpenFormosa/blackbear-asr && cd blackbear-asr
   pip install -e .
   ```

2. Transcribe a recording. The first run downloads the weights from Hugging Face; fill in the access form on the model page first (approved automatically):

   ```python
   from blackbear_ice.api import BlackBearASR
   asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr")
   print(asr.transcribe("audio.wav"))
   ```

3. You will see a punctuated transcript. If nobody speaks in the recording, it prints 「（沒有語音）」 ("no speech").

## Installation

| Item | Requirement |
| --- | --- |
| Python | 3.12 or later |
| OS | Linux, macOS |
| Hardware | NVIDIA GPU recommended; 8 GB of GPU memory is enough. Inference on one clip of up to 30 s peaks at about 5.4 GB (bf16, batch 1, measured). CPU works but is slower. Fine-tuning needs more; see the [fine-tuning tutorial](docs/tutorials/05-finetune.en.md) |
| Disk | About 5.4 GB of weights |

See the [installation tutorial](docs/tutorials/01-install.en.md) for details.

## Usage

### Taiwanese to Mandarin captions

Use `language="nan"` for Taiwanese speech. The output is Mandarin-character captions, not Taiwanese characters or romanization.

```python
asr.transcribe("taigi.wav", language="nan")
```

### Hotwords

Give names and terms that may occur, and rare words come out right more often.

```python
asr.transcribe("news.wav", hotwords=["台積電", "輝達"])
```

### Correct another recognizer's draft

```python
asr.transcribe("meeting.wav", draft="output of another recognizer")
```

### Live captions

Updates every 0.64 s. `committed` text is not revised while audio keeps coming; when the recording ends, `final` is a fresh transcript of the whole recording.

```python
for event in asr.stream("talk.wav"):
    print(event["committed"], "|", event["partial"])
```

### Fewer errors, more time

With `joint=True`, the language model and the CTC head choose the sentence together. With `helper`, the model also asks another open recognizer, Qwen3-ASR, when it is unsure. Both are off by default; see the [joint decoding tutorial](docs/tutorials/08-joint-decoding.en.md) for how it works, numbers and limits.

```python
asr.transcribe("a.wav", joint=True)
```

### Ask about a recording

```python
asr.ask("class.wav", "這段音訊有沒有提到「老師」？")
```

You can also ask for no punctuation (`punctuation=False`) or JSON (`json_output=True`). See the [instruction tutorial](docs/tutorials/03-instructions.en.md).

## Results

<p align="center"><img src="assets/results-en.png" alt="Error rates on Mandarin and Taiwanese" width="100%"></p>

| Test | Condition | BlackBear-ASR ↓ | Rank of 12 |
| --- | --- | ---: | --- |
| Taiwanese Mandarin | in-house, 1,000 utterances | **5.28** | 3rd |
| Taiwanese → Mandarin captions | in-house, 1,000 utterances | **15.62** | 3rd |
| University lectures, Mandarin with English | ML2021, 1,000 | **8.82** | 2nd |
| Taiwanese with English words | 429 utterances | **19.16** | 1st (runner-up 44.01) |
| Writes nothing when nobody speaks (↑) | 480 clips | **100 %** | 1st (runner-up 83.1 %) |
| Read Mandarin | Common Voice zh-TW, 1,000 | 9.17 | 8th |
| Read Mandarin | FormosaSpeech, 178 | 11.85 | 9th |

**How to read these numbers:** error rate is the number of wrong characters per 100. A Mandarin score of 5.28 means about 5 errors in every 100 characters.

All systems were scored on the same recordings with the same method. In-house test recordings were not used in training; their references were cross-checked with other recognizers, which favors those systems (Qwen3-ASR, Breeze-ASR). More results are on the [model card](https://huggingface.co/OpenFormosa/blackbear-asr).

## Documentation

- [1. Installation](docs/tutorials/01-install.en.md)
- [2. Transcribing Mandarin and Taiwanese](docs/tutorials/02-transcribe.en.md)
- [3. Controlling output with instructions](docs/tutorials/03-instructions.en.md)
- [4. Live captions and batch processing](docs/tutorials/04-streaming.en.md)
- [5. Fine-tuning on your own recordings](docs/tutorials/05-finetune.en.md)
- [6. Faster inference on Apple Silicon Macs (MLX)](docs/tutorials/06-apple-silicon.md) (Traditional Chinese only for now)
- [8. Joint decoding, and a second recognizer when unsure](docs/tutorials/08-joint-decoding.en.md)
- [Usage report for general readers](docs/USAGE_REPORT.md)

Steps 1 to 5 are in English; step 6 is in Traditional Chinese for now.

## Limitations

- Heavy noise: at 0 dB the error rate rises from 5.20 to 14.31 (in-house Mandarin, 300 utterances), the largest drop among all systems.
- Read-aloud Mandarin trails the best systems by about 5 to 6 points.
- Full English and Japanese sentences (49.03, 44.42) and Hakka (55.91) are not usable yet.
- With two people talking at once, the second speaker has many more errors.
- Taiwanese output is Mandarin-character captions.
- Always have a person check output for medical, legal or news use.

## Contributing

OpenFormosa is a community project. Everyone can be a contributor.

- Questions and discussion: [Discord](https://discord.gg/N4YnrjjcW7) or the [community page](https://openformosa.com/community/)
- Bug reports and feature ideas: [Issues](../../issues). Describe the recording and the expected output; please do not upload recordings with personal data.
- Pull requests: please read [CONTRIBUTING.md](CONTRIBUTING.md) first
- General contact: <hello@openformosa.com>
- Security: <security@openformosa.com> (please do not open a public issue)
- Code of conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md); report to <conduct@openformosa.com>

## License

The code and documentation in this repository are released under the [Apache License 2.0](LICENSE), © 2026 OpenFormosa contributors.

The model weights are also released under the Apache License 2.0.

The code in `third_party/mamba_ssm_triton` keeps its original terms (Apache License 2.0); see [NOTICE](NOTICE).

## Acknowledgements

See the [acknowledgements on the OpenFormosa website](https://openformosa.com/community/#thanks).

## Citation

```bibtex
@misc{openformosablackbearasr2026,
  title  = {{BlackBear-ASR}: Streaming Speech Recognition for Taiwanese Mandarin and Taiwanese},
  author = {{OpenFormosa contributors}},
  year   = {2026},
  url    = {https://github.com/OpenFormosa/blackbear-asr}
}
```
