#!/usr/bin/env python3
"""Common Voice zh-TW test clips -> the manifest that scripts/evaluate.py reads, picked by the rule behind README.md.

    python eval/common_voice/prepare.py --cv-dir cv-corpus-22.0-2025-06-20/zh-TW --out eval/common_voice/test-1000.jsonl
    python eval/common_voice/prepare.py --cv-dir .../zh-TW --limit 0 --out eval/common_voice/test-all.jsonl   # every clip

--cv-dir is the language folder of a Common Voice release (CC0): it holds test.tsv, clips/ and, in recent releases,
clip_durations.tsv.  Which clips (blackbear_ice.evaluation.scoring.select_clips, the same function as the README numbers):
  1. sort the `path` column of test.tsv by sha256(f'{seed}{path}') (seed 11) and keep the first --limit (1,000);
  2. then drop clips with an empty sentence, a missing audio file, or a length outside 0.3 - 32.5 s.
Lengths come from clip_durations.tsv when it is there, otherwise from the audio file (soundfile; MP3 needs libsndfile 1.1+).
Every dropped clip is counted by reason.  Nothing is copied: the manifest points at the clips where they are.
"""
import argparse, csv, json, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from blackbear_ice.evaluation.scoring import select_clips   # noqa: E402

MIN_SECONDS, MAX_SECONDS = 0.3, 32.5


def read_tsv(path):
    csv.field_size_limit(1 << 24)
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE))


def clip_durations(cv_dir):
    """{clip file name: seconds} from clip_durations.tsv (columns clip, duration[ms]), or {} when the release has none."""
    p = Path(cv_dir) / 'clip_durations.tsv'
    if not p.exists(): return {}
    out = {}
    for r in read_tsv(p):
        name = r.get('clip') or r.get('path'); ms = r.get('duration[ms]') or r.get('duration')
        if name and ms: out[name] = float(ms) / 1000
    return out


def audio_seconds(path):
    try:
        import soundfile as sf
        return sf.info(str(path)).duration
    except Exception: return None


def prepare(cv_dir, split='test', limit=1000, seed=11, language='zh'):
    """Returns (manifest rows, Counter of dropped clips by reason, total seconds kept)."""
    cv_dir = Path(cv_dir); rows = read_tsv(cv_dir / f'{split}.tsv')
    if rows and ('path' not in rows[0] or 'sentence' not in rows[0]):
        raise ValueError(f'{split}.tsv needs the columns path and sentence, found {sorted(rows[0])}')
    picked = select_clips([r['path'] for r in rows], limit=limit, seed=seed)
    lengths = clip_durations(cv_dir); dropped = Counter(); out = []; seconds = 0.0
    for r in sorted((r for r in rows if r['path'] in picked), key=lambda r: r['path']):
        audio = cv_dir / 'clips' / r['path']; text = (r['sentence'] or '').strip()
        if not text: dropped['empty sentence'] += 1; continue
        if not audio.exists(): dropped['audio file missing'] += 1; continue
        d = lengths.get(r['path']) or audio_seconds(audio)
        if d is None: dropped['length unknown (audio unreadable)'] += 1; continue
        if not MIN_SECONDS <= d <= MAX_SECONDS: dropped[f'outside {MIN_SECONDS}-{MAX_SECONDS} s'] += 1; continue
        out.append({'audio': str(audio.resolve()), 'text': text, 'language': language}); seconds += d
    return out, dropped, seconds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cv-dir', required=True, help='the zh-TW folder of a Common Voice release')
    ap.add_argument('--split', default='test'); ap.add_argument('--limit', type=int, default=1000, help='0 = every clip')
    ap.add_argument('--seed', type=int, default=11); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if not (Path(a.cv_dir) / f'{a.split}.tsv').exists(): sys.exit(f'{a.cv_dir}: no {a.split}.tsv (give the zh-TW folder)')
    rows, dropped, seconds = prepare(a.cv_dir, a.split, a.limit, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{len(rows)} clips, {seconds / 3600:.2f} h -> {a.out}')
    for reason, n in dropped.most_common(): print(f'  dropped {n}: {reason}')


if __name__ == '__main__': main()
