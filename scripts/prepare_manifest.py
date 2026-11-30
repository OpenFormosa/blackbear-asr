#!/usr/bin/env python3
"""Turn your recordings and transcripts into the train.jsonl / dev.jsonl that scripts/finetune.py reads.

Two kinds of input:

    # 1. a folder of audio files, each with a transcript of the same name (clips/0001.wav + clips/0001.txt)
    python scripts/prepare_manifest.py --folder clips/ --language zh --out data/

    # 2. a table (TSV or CSV) with one row per clip, e.g. Common Voice's train.tsv (columns path, sentence, client_id)
    python scripts/prepare_manifest.py --table cv/train.tsv --audio-root cv/clips --audio-col path --text-col sentence \
        --speaker-col client_id --language zh --out data/

What it checks, so that training does not stop halfway: the audio file exists and can be read, it lasts 1 to 30 seconds,
the transcript is not empty, and the same clip does not appear twice.  Every dropped clip is counted by reason.

The development set is held out by speaker when a speaker column (or --speaker-from-folder) is given: no speaker is in both
files, so the development error rate is not too optimistic.  Without speakers it is a random share of the clips.
Paths in the output are absolute, so the jsonl files can be moved.
"""
import argparse, csv, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

AUDIO = {'.wav', '.flac', '.mp3', '.ogg', '.opus', '.m4a'}
LANGUAGES = ('zh', 'nan', 'auto', 'hak', 'en', 'ja')


def from_folder(folder, speaker_from_folder):
    rows = []
    for p in sorted(Path(folder).rglob('*')):
        if p.suffix.lower() not in AUDIO: continue
        t = p.with_suffix('.txt')
        rows.append(dict(audio=p, text=t.read_text(encoding='utf-8').strip() if t.exists() else '',
                         speaker=p.parent.name if speaker_from_folder else None))
    return rows


def from_table(table, root, audio_col, text_col, speaker_col):
    delim = '\t' if Path(table).suffix.lower() in ('.tsv', '.txt') else ','
    root = Path(root) if root else Path(table).resolve().parent; rows = []
    with open(table, encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f, delimiter=delim, quoting=csv.QUOTE_NONE if delim == '\t' else csv.QUOTE_MINIMAL)
        for col in (audio_col, text_col) + ((speaker_col,) if speaker_col else ()):
            if col not in (reader.fieldnames or []): sys.exit(f'{table}: no column "{col}" (columns: {reader.fieldnames})')
        for r in reader:
            p = Path(r[audio_col]); p = p if p.is_absolute() else root / p
            rows.append(dict(audio=p, text=(r[text_col] or '').strip(), speaker=r[speaker_col] if speaker_col else None))
    return rows


def duration(path):
    import soundfile as sf
    try: return sf.info(str(path)).duration
    except Exception:
        try:                                   # formats libsndfile cannot read (e.g. some m4a): decode once
            from blackbear_ice.api import load_audio
            return len(load_audio(path)) / 16000
        except Exception: return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--folder', help='folder of audio files with a .txt transcript of the same name')
    src.add_argument('--table', help='TSV / CSV with one row per clip')
    ap.add_argument('--audio-root', help='folder the audio paths in --table are relative to (default: the table\'s folder)')
    ap.add_argument('--audio-col', default='audio'); ap.add_argument('--text-col', default='text'); ap.add_argument('--speaker-col')
    ap.add_argument('--speaker-from-folder', action='store_true', help='--folder: the sub-folder name is the speaker')
    ap.add_argument('--language', default='zh', choices=LANGUAGES); ap.add_argument('--instruction', help='optional instruction for every row')
    ap.add_argument('--out', required=True, help='output folder for train.jsonl and dev.jsonl')
    ap.add_argument('--dev-fraction', type=float, default=0.05); ap.add_argument('--max-dev', type=int, default=200)
    ap.add_argument('--limit', type=int, help='keep only this many clips (a quick first run)'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

    rows = from_folder(a.folder, a.speaker_from_folder) if a.folder else from_table(a.table, a.audio_root, a.audio_col, a.text_col, a.speaker_col)
    rng = random.Random(a.seed)
    if a.limit and len(rows) > a.limit: rng.shuffle(rows); rows = rows[:a.limit]
    dropped = Counter(); seen = set(); kept = []
    for r in rows:
        key = str(Path(r['audio']).resolve())
        if key in seen: dropped['listed twice'] += 1; continue
        seen.add(key)
        if not r['text']: dropped['empty transcript'] += 1; continue
        if not Path(r['audio']).exists(): dropped['audio file missing'] += 1; continue
        d = duration(r['audio'])
        if d is None: dropped['audio unreadable'] += 1; continue
        if d < 1: dropped['shorter than 1 s'] += 1; continue
        if d > 30: dropped['longer than 30 s (cut it first)'] += 1; continue
        r['seconds'] = d; kept.append(r)
    if not kept: sys.exit(f'no usable clips; dropped: {dict(dropped)}')

    # development set: whole speakers when they are known, otherwise a random share of the clips
    n_dev = min(a.max_dev, max(1, round(len(kept) * a.dev_fraction)))
    by_spk = defaultdict(list)
    for i, r in enumerate(kept): by_spk[r['speaker'] if r['speaker'] else f'#{i}'].append(i)
    spk = list(by_spk); rng.shuffle(spk); dev = set()
    for s in spk:
        if len(dev) >= n_dev: break
        if len(by_spk) > 1 and len(dev) + len(by_spk[s]) > 2 * n_dev: continue   # skip a speaker who alone would fill the dev set
        dev.update(by_spk[s])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); hours = Counter()
    with open(out / 'train.jsonl', 'w', encoding='utf-8') as ft, open(out / 'dev.jsonl', 'w', encoding='utf-8') as fd:
        for i, r in enumerate(kept):
            row = {'audio': str(Path(r['audio']).resolve()), 'text': r['text'], 'language': a.language}
            if a.instruction: row['instruction'] = a.instruction
            part = 'dev' if i in dev else 'train'; hours[part] += r['seconds'] / 3600
            (fd if part == 'dev' else ft).write(json.dumps(row, ensure_ascii=False) + '\n')
    n_train = len(kept) - len(dev)
    print(f'train.jsonl: {n_train} clips, {hours["train"]:.2f} h')
    print(f'dev.jsonl:   {len(dev)} clips, {hours["dev"]:.2f} h' + ('  (held out by speaker)' if any(r['speaker'] for r in kept) else '  (random clips; give speakers with --speaker-col to hold out whole speakers)'))
    if dropped: print('dropped:', ', '.join(f'{k} {v}' for k, v in dropped.most_common()))
    print('wrote', out / 'train.jsonl', 'and', out / 'dev.jsonl')


if __name__ == '__main__': main()
