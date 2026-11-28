import pytest
pytest.importorskip('cn2an'); pytest.importorskip('opencc')
from blackbear_ice.evaluation.scoring import units, collapse, error_rate


def test_punctuation_width_and_case():
    assert units('他說：「你好」。') == list('他說你好')
    assert units('ＡＢＣ abc') == ['abc', 'abc']


def test_simplified_to_traditional():
    assert units('这里是台湾') == units('這裡是台灣')


def test_numbers_read_in_chinese():
    assert units('我有23元') == list('我有二十三元')
    assert units('GPT-4') == ['gpt', '四']


def test_mixed_units():
    assert units('我用iPhone 15') == ['我', '用', 'iphone', '十', '五']


def test_collapse_loops():
    assert collapse(list('好' * 10)) == ['好']
    assert collapse(list('謝謝大家' * 4)) == list('謝謝大家')
    assert collapse(list('好好')) == list('好好')


def test_error_rate():
    assert error_rate([('我有23元。', '我有二十三元')]) == 0
    assert error_rate([('今天天氣很好', '今天天器很好')]) == pytest.approx(1 / 6)


def test_select_clips_is_deterministic():
    from blackbear_ice.evaluation.scoring import select_clips
    names = [f'common_voice_zh-TW_{i}.mp3' for i in range(5000)]
    a = select_clips(names); assert len(a) == 1000 and a == select_clips(list(reversed(names)))
