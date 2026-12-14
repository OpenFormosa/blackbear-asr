import importlib.util, json, subprocess, sys
from pathlib import Path

import pytest
pytest.importorskip('cn2an'); pytest.importorskip('opencc')
from blackbear_ice.evaluation.scoring import select_clips

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'eval' / 'common_voice'


def _load(name):
    spec = importlib.util.spec_from_file_location(f'cv_{name}', HERE / f'{name}.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


prepare, score = _load('prepare'), _load('score')


def fake_release(tmp_path, n=40):
    """A Common Voice-shaped folder with empty clip files: lengths come from clip_durations.tsv, so no audio is decoded."""
    cv = tmp_path / 'zh-TW'; (cv / 'clips').mkdir(parents=True)
    names = [f'common_voice_zh-TW_{i:08d}.mp3' for i in range(n)]
    lines = ['client_id\tpath\tsentence\tup_votes']; durations = ['clip\tduration[ms]']
    for i, name in enumerate(names):
        sentence = '' if i == 1 else f'這是第{i}句"引號"測試'     # a quote: Common Voice tsv files are not CSV-quoted
        lines.append(f'spk{i % 5}\t{name}\t{sentence}\t2')
        durations.append(f'{name}\t{100 if i == 2 else 40000 if i == 3 else 3000}')
        if i != 4: (cv / 'clips' / name).write_bytes(b'')
    (cv / 'test.tsv').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (cv / 'clip_durations.tsv').write_text('\n'.join(durations) + '\n', encoding='utf-8')
    return cv, names


def test_prepare_uses_the_readme_selection_and_counts_drops(tmp_path):
    cv, names = fake_release(tmp_path)
    rows, dropped, seconds = prepare.prepare(cv, limit=10)
    chosen = select_clips(names, limit=10)
    kept = {Path(r['audio']).name for r in rows}
    assert kept <= chosen and len(kept) + sum(dropped.values()) == 10
    reasons = {names[1]: 'empty sentence', names[2]: 'outside 0.3-32.5 s', names[3]: 'outside 0.3-32.5 s',
               names[4]: 'audio file missing'}
    expected = {}
    for name, reason in reasons.items():
        if name in chosen: expected[reason] = expected.get(reason, 0) + 1
    assert dict(dropped) == expected
    assert seconds == pytest.approx(3.0 * len(rows))
    assert all(r['language'] == 'zh' and '"引號"' in r['text'] for r in rows)


def test_prepare_every_clip(tmp_path):
    cv, names = fake_release(tmp_path)
    rows, dropped, _ = prepare.prepare(cv, limit=0)
    assert len(rows) == len(names) - 4
    assert dropped == {'empty sentence': 1, 'outside 0.3-32.5 s': 2, 'audio file missing': 1}


def test_prepare_cli_writes_a_manifest_evaluate_can_read(tmp_path):
    cv, _ = fake_release(tmp_path); out = tmp_path / 'm.jsonl'
    run = subprocess.run([sys.executable, str(HERE / 'prepare.py'), '--cv-dir', str(cv), '--limit', '0', '--out', str(out)],
                         capture_output=True, text=True, encoding='utf-8')
    assert run.returncode == 0, run.stderr
    rows = [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 36 and set(rows[0]) == {'audio', 'text', 'language'} and Path(rows[0]['audio']).is_absolute()
    assert 'dropped 2: outside 0.3-32.5 s' in run.stdout


def test_score_matches_scoring_module(tmp_path):
    rows = [{'reference': '我有23元。', 'hypothesis': '我有二十三元'},
            {'reference': '今天天氣很好', 'hypothesis': '今天天器很好'},
            {'reference': '好', 'hypothesis': '好' * 12}]
    s = score.summary(rows)
    assert s['clips'] == 3 and s['reference_units'] == 13
    assert s['error_rate'] == pytest.approx(1 / 13)                     # the loop guard keeps one '好'
    assert s['error_rate_without_loop_guard'] == pytest.approx(12 / 13)
    assert score.worst(rows, 1)[0]['reference'] == '今天天氣很好'
    p = tmp_path / 'h.jsonl'; p.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows), encoding='utf-8')
    run = subprocess.run([sys.executable, str(HERE / 'score.py'), str(p)], capture_output=True, text=True, encoding='utf-8')
    assert run.returncode == 0 and 'error rate 7.69%' in run.stdout
