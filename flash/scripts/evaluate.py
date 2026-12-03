#!/usr/bin/env python3
"""Error rate and speed of BlackBear-Flash-ASR on a manifest, scored like BlackBear-ASR's README numbers.

    python scripts/evaluate.py --model OpenFormosa/blackbear-flash-asr --manifest data/dev.jsonl --out runs/dev.jsonl
"""
import argparse, json, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from blackbear_flash.api import BlackBearFlash, load_audio, SAMPLE_RATE  # noqa: E402
from blackbear_flash.scoring import error_rate  # noqa: E402
from finetune import read_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='OpenFormosa/blackbear-flash-asr'); ap.add_argument('--manifest', required=True)
    ap.add_argument('--limit', type=int); ap.add_argument('--out'); ap.add_argument('--device'); ap.add_argument('--dtype', default='auto')
    a = ap.parse_args()
    rows = read_manifest(a.manifest); rows = rows[:a.limit] if a.limit else rows
    asr = BlackBearFlash.from_pretrained(a.model, device=a.device, dtype=a.dtype)
    by_lang = {}
    for r in rows: by_lang.setdefault(r.get('language', 'zh'), []).append(r)
    audio_s = sum(len(load_audio(r['audio'])) for r in rows) / SAMPLE_RATE
    if asr.device.type == 'cuda': torch.cuda.synchronize()
    t0 = time.time(); results = []
    for lang, rs in by_lang.items():
        hyps = asr.transcribe_batch([r['audio'] for r in rs], language=lang)
        results += [(lang, r, h) for r, h in zip(rs, hyps)]
    if asr.device.type == 'cuda': torch.cuda.synchronize()
    wall = time.time() - t0
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            for lang, r, h in results: f.write(json.dumps({'audio': r['audio'], 'language': lang, 'reference': r['text'], 'hypothesis': h}, ensure_ascii=False) + '\n')
    for lang in by_lang:
        ps = [(r['text'], h) for l, r, h in results if l == lang]
        print(f'{lang}: error rate {100 * error_rate(ps):.2f}% on {len(ps)} clips')
    print(f'{audio_s / 3600:.2f} h of audio in {wall:.1f} s (includes reading the files): {audio_s / wall:.0f}x faster than real time on {asr.device}')


if __name__ == '__main__': main()
