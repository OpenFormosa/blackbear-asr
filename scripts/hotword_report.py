#!/usr/bin/env python3
"""Hotword report: recall of listed words and listed words written without being said, from text only.

    python scripts/hotword_report.py segments.jsonl --hotwords hotwords.json
    python scripts/hotword_report.py segments.jsonl --hotwords hotwords.json --markdown report.md --json report.json
    python scripts/hotword_report.py --check hotwords.json

segments.jsonl, one segment per line:
    {"id": "0001", "hypothesis": "...", "reference": "..."}                       a human reference
    {"id": "0001", "hypothesis": "...", "comparisons": {"no_hotwords": "...", "other_asr": "..."}}   no reference
    an optional "hotwords": [...] on a line overrides --hotwords for that segment.
hotwords.json: one list shared by the whole recording (["國喬", "QoQ"]) or one list per segment id ({"0001": [...]}).

Matching and counting: src/blackbear_ice/evaluation/hotwords.py.  The report holds segment ids, listed words and counts,
never segment text, so it can be pasted into an issue.  With comparisons instead of a reference, flagged segments are
candidates to read, not confirmed insertions.  Needs: opencc (installed with the package).
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from blackbear_ice.evaluation.hotwords import check_hotwords, scan   # noqa: E402


def load_jsonl(path):
    rows = []
    for n, line in enumerate(open(path, encoding='utf-8'), 1):
        if not line.strip(): continue
        try: rows.append(json.loads(line))
        except json.JSONDecodeError as e: sys.exit(f'{path}:{n}: not JSON ({e.msg})')
        if 'id' not in rows[-1]: sys.exit(f'{path}:{n}: no "id"')
    return rows


def pct(x):
    return '-' if x is None else f'{100 * x:.1f}%'


def markdown(r):
    review = r['basis'] == 'comparison'
    out = ['# Hotword report', '',
           f'Basis: {"comparison outputs (no human reference): flags are candidates to read, not confirmed insertions" if review else "human reference"}.',
           '', '| Segments | With a listed word written but not said | Listed words said | Written and said | Recall | Written, not said |',
           '| --- | --- | --- | --- | --- | --- |',
           f'| {r["segments"]} | {r["segments_with_insertion"]} ({pct(r["segment_insertion_rate"])}) | {r["said"]} | {r["matched"]} '
           f'| {pct(r["recall"])} | {r["inserted"]} |', '', '## Per word', '',
           '| Word | Segments given | Said | Written | Written and said | Written, not said |', '| --- | --- | --- | --- | --- | --- |']
    for w, c in sorted(r['words'].items(), key=lambda kv: (-kv[1]['inserted'], kv[0])):
        out.append(f'| {w} | {c["segments"]} | {c["said"]} | {c["written"]} | {c["matched"]} | {c["inserted"]} |')
    out += ['', '## Segments to read' if review else '## Segments with an insertion', '']
    out += [f'- `{f["id"]}`: ' + ', '.join(f'{w} ×{k}' for w, k in f['inserted'].items()) for f in r['flagged']] or ['None.']
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('segments', nargs='?', help='segments.jsonl')
    ap.add_argument('--hotwords', help='hotwords.json: one shared list, or {segment id: list}')
    ap.add_argument('--check', metavar='HOTWORDS_JSON', help='only check a hotword file and exit (status 1 on problems)')
    ap.add_argument('--markdown', help='also write the report as Markdown'); ap.add_argument('--json', help='also write it as JSON')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')   # redirected output otherwise uses the locale encoding (cp950 on Windows in Taiwan)

    if a.check:
        data = json.load(open(a.check, encoding='utf-8'))
        lists = data if isinstance(data, dict) else {'(shared)': data}
        problems = [f'{k}: {p}' for k, ws in lists.items() for p in check_hotwords(ws)]
        print('\n'.join(problems) if problems else f'{a.check}: no problems found')
        sys.exit(1 if problems else 0)
    if not a.segments: ap.error('segments.jsonl is required (or use --check)')

    rows = load_jsonl(a.segments)
    hotwords = json.load(open(a.hotwords, encoding='utf-8')) if a.hotwords else None
    if hotwords is None and not any('hotwords' in r for r in rows): ap.error('no hotwords: give --hotwords or a "hotwords" field')
    try: r = scan(rows, hotwords)
    except ValueError as e: sys.exit(str(e))
    what = 'with a listed word written but not said' if r['basis'] == 'reference' else 'flagged to read (no comparison wrote the word)'
    print(f'{r["segments"]} segments ({r["basis"]}): {r["segments_with_insertion"]} {what} '
          f'({pct(r["segment_insertion_rate"])}), recall {pct(r["recall"])} ({r["matched"]}/{r["said"]})')
    if a.markdown: Path(a.markdown).write_text(markdown(r), encoding='utf-8')
    if a.json: Path(a.json).write_text(json.dumps(r, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__': main()
