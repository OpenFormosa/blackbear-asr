#!/usr/bin/env python3
"""Error rate of a BlackBear-ASR model on a manifest, scored exactly as the numbers in README.md.

    python scripts/evaluate.py --model OpenFormosa/blackbear-asr --manifest data/dev.jsonl
    python scripts/evaluate.py --model runs/my-blackbear-asr --manifest data/dev.jsonl --out runs/dev-after.jsonl

Manifest: the jsonl that scripts/finetune.py reads ({"audio", "text", "language"} per line).
Scoring: src/blackbear_ice/evaluation/scoring.py (NFKC, numbers read out in Chinese, Simplified -> Traditional, punctuation
dropped; Han characters are compared one by one, other words whole).  Needs: pip install -e ".[eval]"
Run it once before fine-tuning and once after, on the same manifest, and compare.
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from blackbear_ice.api import BlackBearASR, LANGUAGE_TASK   # noqa: E402
from blackbear_ice.evaluation.scoring import error_rate   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='OpenFormosa/blackbear-asr', help='release folder, fine-tuned folder or Hugging Face repo id')
    ap.add_argument('--manifest', required=True); ap.add_argument('--limit', type=int, help='first N rows only')
    ap.add_argument('--out', help='write one JSON line per clip: audio, reference, hypothesis'); ap.add_argument('--device')
    a = ap.parse_args()
    base = Path(a.manifest).resolve().parent; rows = []
    for line in open(a.manifest, encoding='utf-8'):
        if line.strip(): rows.append(json.loads(line))
    rows = rows[:a.limit] if a.limit else rows
    asr = BlackBearASR.from_pretrained(a.model, device=a.device); pairs = {}; t0 = time.time()
    out = open(a.out, 'w', encoding='utf-8') if a.out else None
    for i, r in enumerate(rows, 1):
        lang = r.get('language', 'zh')
        if lang not in LANGUAGE_TASK: sys.exit(f'row {i}: language must be one of {sorted(LANGUAGE_TASK)}')
        p = Path(r['audio']); p = p if p.is_absolute() else base / p
        hyp = asr.transcribe(str(p), language=lang, instruction=r.get('instruction'))
        pairs.setdefault(lang, []).append((r['text'], hyp))
        if out: out.write(json.dumps({'audio': str(p), 'reference': r['text'], 'hypothesis': hyp}, ensure_ascii=False) + '\n')
        if i % 50 == 0: print(f'{i}/{len(rows)} clips, {time.time() - t0:.0f}s', flush=True)
    if out: out.close()
    for lang, ps in sorted(pairs.items()):
        print(f'{lang}: error rate {100 * error_rate(ps):.2f}% on {len(ps)} clips')
    if len(pairs) > 1: print(f'all: error rate {100 * error_rate([p for ps in pairs.values() for p in ps]):.2f}% on {len(rows)} clips')


if __name__ == '__main__': main()
