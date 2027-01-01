import json, os, subprocess, sys
from pathlib import Path

import pytest
pytest.importorskip('opencc')
from blackbear_ice.evaluation.hotwords import check_hotwords, count, hotwords_for, normalize, scan

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'examples' / 'hotword_report'


def test_normalize_width_script_case_and_variants():
    assert normalize('ＱｏＱ') == 'qoq'
    assert normalize('胃镜') == normalize('胃鏡')
    assert normalize('臺東') == normalize('台東')
    assert normalize(' a \n b ') == 'a b'


def test_count_respects_latin_and_digit_boundaries():
    assert count('ROE 和 roe', 'ROE') == 2
    assert count('PROBE', 'ROE') == 0 and count('PROBE', 'ROB') == 0
    assert count('iPhone 150', 'iPhone 15') == 0 and count('iPhone 15。', 'iPhone 15') == 1
    assert count('Q&A 時間', 'QA') == 0
    assert count('胃鏡檢查', '胃鏡') == 1           # Han characters have no word boundary
    assert count('花蓮花蓮花蓮', '花蓮花蓮') == 1     # no overlap
    assert count('anything', '') == 0


def test_check_hotwords():
    assert check_hotwords(['國喬', 'QoQ']) == []
    problems = ' / '.join(check_hotwords(['胃鏡', '胃鏡檢查', 'qoq', 'QoQ', '', '三月五日', 'B2']))
    assert 'part of' in problems and 'repeats' in problems and 'empty' in problems
    assert "'三月五日' holds a number" in problems and "'B2' holds a number" in problems
    assert any('at most' in p for p in check_hotwords([f'詞{chr(0x4e00 + i)}' for i in range(8)]))
    assert check_hotwords('胃鏡') == ['a hotword list must be a JSON list of strings']


def test_hotwords_for_shared_per_segment_and_override():
    rows = [{'id': 1}, {'id': 'b'}, {'id': 'c', 'hotwords': ['x']}]
    assert hotwords_for(rows, ['a']) == {'1': ['a'], 'b': ['a'], 'c': ['x']}
    assert hotwords_for(rows, {'1': ['p'], 'b': ['q']}) == {'1': ['p'], 'b': ['q'], 'c': ['x']}


def test_scan_counts_occurrences_not_presence():
    rows = [{'id': 'a', 'reference': '花蓮的海很漂亮', 'hypothesis': '花蓮的海很漂亮，花蓮'},
            {'id': 'b', 'reference': '我們去台東', 'hypothesis': '我們去臺東'},
            {'id': 'c', 'reference': '今天下雨', 'hypothesis': '今天下雨'}]
    r = scan(rows, ['花蓮', '台東'])
    assert r['basis'] == 'reference' and r['segments'] == 3
    assert r['said'] == 2 and r['matched'] == 2 and r['recall'] == 1.0
    assert r['inserted'] == 1 and r['flagged'] == [{'id': 'a', 'inserted': {'花蓮': 1}}]
    assert r['segment_insertion_rate'] == pytest.approx(1 / 3)
    assert r['words']['花蓮'] == {'segments': 3, 'said': 1, 'written': 2, 'matched': 1, 'inserted': 1}


def test_scan_without_reference_uses_the_most_any_comparison_wrote():
    rows = [{'id': 'a', 'hypothesis': '國喬今年', 'comparisons': {'plain': '國強今年', 'other': '國橋今年'}},
            {'id': 'b', 'hypothesis': '國喬', 'comparisons': {'plain': '國喬', 'other': '國橋'}}]
    r = scan(rows, ['國喬'])
    assert r['basis'] == 'comparison'
    assert [f['id'] for f in r['flagged']] == ['a']     # a fix the comparisons missed is flagged too: read it
    assert r['said'] == 1 and r['matched'] == 1


def test_scan_never_copies_segment_text():
    rows = [{'id': 'a', 'reference': '秘密的句子', 'hypothesis': '秘密的句子花蓮'}]
    assert '秘密' not in json.dumps(scan(rows, ['花蓮']), ensure_ascii=False)


def test_scan_rejects_bad_rows():
    with pytest.raises(ValueError, match='without reference'):
        scan([{'id': 'a', 'hypothesis': 'x'}], ['x'])
    with pytest.raises(ValueError, match='mix'):
        scan([{'id': 'a', 'hypothesis': 'x', 'reference': 'x'}, {'id': 'b', 'hypothesis': 'x', 'comparisons': {'p': 'x'}}], ['x'])
    with pytest.raises(ValueError, match='repeat'):
        scan([{'id': 'a', 'hypothesis': 'x', 'reference': 'x'}, {'id': 'a', 'hypothesis': 'x', 'reference': 'x'}], ['x'])


def test_cli_on_the_example(tmp_path):
    md, js = tmp_path / 'r.md', tmp_path / 'r.json'
    run = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'hotword_report.py'), str(EXAMPLE / 'segments.jsonl'),
                          '--hotwords', str(EXAMPLE / 'hotwords.json'), '--markdown', str(md), '--json', str(js)],
                         capture_output=True, text=True, encoding='utf-8')
    assert run.returncode == 0, run.stderr
    r = json.loads(js.read_text(encoding='utf-8'))
    assert r['segments'] == 6 and r['segments_with_insertion'] == 2 and r['recall'] == 1.0
    assert [f['id'] for f in r['flagged']] == ['s03', 's05']
    assert '| 花蓮 | 6 | 2 | 4 | 2 | 2 |' in md.read_text(encoding='utf-8')


def test_cli_check(tmp_path):
    bad = tmp_path / 'bad.json'; bad.write_text(json.dumps({'s1': ['胃鏡', '胃鏡檢查']}, ensure_ascii=False), encoding='utf-8')
    script = str(ROOT / 'scripts' / 'hotword_report.py')
    ok = subprocess.run([sys.executable, script, '--check', str(EXAMPLE / 'hotwords.json')], capture_output=True, text=True, encoding='utf-8')
    assert ok.returncode == 0
    no = subprocess.run([sys.executable, script, '--check', str(bad)], capture_output=True, text=True, encoding='utf-8')
    assert no.returncode == 1 and 's1:' in no.stdout


def test_cli_check_prints_words_the_locale_cannot_encode(tmp_path):
    bad = tmp_path / 'bad.json'; bad.write_text(json.dumps({'s1': ['胃镜', '胃镜检查']}, ensure_ascii=False), encoding='utf-8')
    run = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'hotword_report.py'), '--check', str(bad)], capture_output=True,
                         text=True, encoding='utf-8', env={**os.environ, 'PYTHONIOENCODING': 'cp950'})   # as on Windows in Taiwan
    assert run.returncode == 1 and '胃镜' in run.stdout, run.stderr
