#!/usr/bin/env python3
"""Score saved hypotheses again, without the model: the jsonl that scripts/evaluate.py --out writes, or the same shape from
any other ASR system, so that every system is scored by the same rule.

    python eval/common_voice/score.py runs/cv-test-1000.jsonl
    python eval/common_voice/score.py runs/cv-test-1000.jsonl --worst 20       # also list the clips with the most errors

Each line: {"reference": "...", "hypothesis": "..."} (other fields such as "audio" are kept but not used).
Scoring: blackbear_ice.evaluation.scoring (NFKC, numbers read out in Chinese, OpenCC s2tw, lower case, punctuation dropped;
Han characters one by one, other words whole).  The README numbers use the loop guard (`collapse`); the rate without it is
printed too.  Needs: pip install -e ".[eval]"
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from blackbear_ice.evaluation.scoring import collapse, edit_distance, error_rate, units   # noqa: E402


def load(path):
    rows = []
    for n, line in enumerate(open(path, encoding='utf-8'), 1):
        if not line.strip(): continue
        r = json.loads(line)
        if 'reference' not in r or 'hypothesis' not in r: sys.exit(f'{path}:{n}: needs "reference" and "hypothesis"')
        rows.append(r)
    return rows


def summary(rows):
    pairs = [(r['reference'], r['hypothesis']) for r in rows]
    units_n = sum(len(units(ref)) for ref, _ in pairs)
    return {'clips': len(pairs), 'reference_units': units_n,
            'error_rate': error_rate(pairs), 'error_rate_without_loop_guard': error_rate(pairs, guard=False)}


def worst(rows, k):
    scored = []
    for r in rows:
        ref = units(r['reference'])
        if ref: scored.append((edit_distance(ref, collapse(units(r['hypothesis']))), len(ref), r))
    scored.sort(key=lambda t: (-t[0], -t[0] / t[1]))
    return [{'errors': e, 'units': n, **r} for e, n, r in scored[:k]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('hypotheses'); ap.add_argument('--worst', type=int, default=0, help='list the N clips with the most errors')
    ap.add_argument('--json', help='also write the summary as JSON')
    a = ap.parse_args()
    rows = load(a.hypotheses); s = summary(rows)
    print(f'{s["clips"]} clips, {s["reference_units"]} reference units: error rate {100 * s["error_rate"]:.2f}% '
          f'({100 * s["error_rate_without_loop_guard"]:.2f}% without the loop guard)')
    for w in worst(rows, a.worst):
        print(f'{w["errors"]:4d}/{w["units"]:<4d} {w.get("audio", "")}\n     ref: {w["reference"]}\n     hyp: {w["hypothesis"]}')
    if a.json: Path(a.json).write_text(json.dumps(s, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__': main()
