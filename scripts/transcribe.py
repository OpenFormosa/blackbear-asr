#!/usr/bin/env python3
"""Command line transcription with BlackBear-ASR.

    python scripts/transcribe.py audio.wav                                   # Taiwanese Mandarin
    python scripts/transcribe.py --language nan drama.wav                    # Taiwanese Hokkien -> Mandarin-character subtitles
    python scripts/transcribe.py --hotwords 台積電,黃仁勳 news.wav            # words that may occur
    python scripts/transcribe.py --no-punct --json a.wav b.wav               # several files, one JSON line each
    python scripts/transcribe.py --ask "這段音訊有沒有提到「老師」？" class.wav
    python scripts/transcribe.py --stream lecture.wav                        # live captions replayed from a file
    python scripts/transcribe.py --segments lecture.wav                      # long recording: one line per window, with times
    python scripts/transcribe.py --normalize class.wav                       # quiet far-field recording: loudness normalization first (ffmpeg)
    python scripts/transcribe.py --joint audio.wav                           # slower, fewer errors: Barbet and the CTC head decide together
    python scripts/transcribe.py --helper audio.wav                          # ... and Qwen3-ASR is asked where Barbet is unsure (downloads it)
    python scripts/transcribe.py --decoder mlx audio.wav                     # Apple Silicon: Barbet decoder in MLX (pip install mlx)
    python scripts/transcribe.py --decoder mlx --encoder mlx audio.wav       # ... and the acoustic encoder too: no PyTorch MPS memory growth
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from blackbear_ice.api import BlackBearASR, LANGUAGE_TASK   # noqa: E402


def main():
    sys.stdout.reconfigure(encoding='utf-8')   # redirected output otherwise uses the locale encoding (cp950 on Windows in Taiwan)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('audio', nargs='+'); ap.add_argument('--model', default='OpenFormosa/blackbear-asr', help='release folder or Hugging Face repo id')
    ap.add_argument('--language', default='zh', choices=sorted(LANGUAGE_TASK)); ap.add_argument('--hotwords', help='comma separated')
    ap.add_argument('--draft', help='a draft transcript to correct (one file only)'); ap.add_argument('--no-punct', action='store_true')
    ap.add_argument('--json', action='store_true', help='print one JSON object per file'); ap.add_argument('--ask', help='a question about the recording')
    ap.add_argument('--stream', action='store_true'); ap.add_argument('--device')
    ap.add_argument('--segments', action='store_true', help='print every window (<= 25 s, cut at pauses) with its start and end time')
    ap.add_argument('--normalize', action='store_true', help='dynamic loudness normalization first (needs ffmpeg); for quiet, far-field recordings')
    ap.add_argument('--decoder', choices=['torch', 'mlx'], default='torch', help='mlx: run the Barbet decoder with MLX on Apple Silicon')
    ap.add_argument('--mlx-quantize', type=int, choices=[0, 4, 8], default=8, help='bits for the MLX decoder linear layers (0 = no quantization)')
    ap.add_argument('--encoder', choices=['torch', 'mlx'], default='torch', help='mlx: run the acoustic encoder with MLX too (needs --decoder mlx)')
    ap.add_argument('--joint', action='store_true', help='joint decoding of Barbet and the CTC head (Taiwanese Mandarin only, several times slower)')
    ap.add_argument('--helper', nargs='?', const='', metavar='REPO', help='joint decoding, and Qwen3-ASR (default Qwen/Qwen3-ASR-1.7B-hf) for the windows Barbet is unsure about')
    a = ap.parse_args()
    if a.encoder == 'mlx' and a.decoder != 'mlx': ap.error('--encoder mlx needs --decoder mlx')
    if (a.joint or a.helper is not None) and (a.stream or a.ask or a.draft or a.hotwords or a.language != 'zh' or a.decoder == 'mlx'):
        ap.error('--joint and --helper work with --language zh and --decoder torch only, without --stream, --ask, --draft or --hotwords')
    asr = BlackBearASR.from_pretrained(a.model, device=a.device, decoder=a.decoder, mlx_quantize=a.mlx_quantize or None, encoder=a.encoder)
    helper = None
    if a.helper is not None:
        from blackbear_ice.joint import Qwen3ASRHelper
        helper = Qwen3ASRHelper.from_pretrained(a.helper or Qwen3ASRHelper.REPO, device=a.device)
    for path in a.audio:
        if a.stream:
            for ev in asr.stream(path, language=a.language):
                print(('[final] ' + ev['final']) if ev['final'] is not None else f"[committed] {ev['committed']} | [partial] {ev['partial']}", flush=True)
            continue
        kw = dict(language=a.language, hotwords=a.hotwords.split(',') if a.hotwords else None, draft=a.draft, punctuation=not a.no_punct, normalize=a.normalize, joint=a.joint, helper=helper)
        if a.segments:
            for s in asr.segments(path, **kw):
                print(json.dumps({'audio': path, **s}, ensure_ascii=False) if a.json else f"[{s['start']:7.2f} - {s['end']:7.2f}] {s['text']}", flush=True)
            continue
        if a.ask: text = asr.ask(path, a.ask)
        else: text = asr.transcribe(path, **kw)
        print(json.dumps({'audio': path, 'text': text}, ensure_ascii=False) if a.json or len(a.audio) > 1 else text, flush=True)


if __name__ == '__main__': main()
