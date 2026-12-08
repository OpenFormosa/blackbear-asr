"""transcribe() on long recordings: cut at pauses into <= 25 s windows; hotword warnings from the field notes."""
import warnings

import numpy as np
import pytest

from blackbear_ice.api import NO_SPEECH, SAMPLE_RATE, WINDOW_SECONDS, BlackBearASR, split_at_pauses

SR = SAMPLE_RATE


def _speech_with_pauses(seconds, pause_every=4.0, pause=0.5, seed=0):
    """noise bursts ("words") separated by quiet gaps; returns the wave and the gap centres in samples"""
    rng = np.random.default_rng(seed)
    wave = (rng.standard_normal(int(seconds * SR)) * 3000).astype(np.int16)
    gaps = []
    t = pause_every
    while t + pause < seconds:
        a, b = int(t * SR), int((t + pause) * SR)
        wave[a:b] = (rng.standard_normal(b - a) * 30).astype(np.int16)
        gaps.append((a, b)); t += pause_every + pause
    return wave, gaps


def test_short_audio_is_one_window():
    w = np.zeros(20 * SR, dtype=np.int16)
    assert split_at_pauses(w) == [(0, len(w))]


def test_windows_cover_everything_and_end_in_pauses():
    w, gaps = _speech_with_pauses(130)
    spans = split_at_pauses(w)
    assert spans[0][0] == 0 and spans[-1][1] == len(w)
    for (a, b), (c, _) in zip(spans, spans[1:]):
        assert b == c
    for a, b in spans:
        assert b - a <= WINDOW_SECONDS * SR
    for _, b in spans[:-1]:   # every inner cut lies inside a quiet gap
        assert any(ga <= b <= gb for ga, gb in gaps), b / SR


def test_no_pause_still_respects_the_limit():
    w = (np.random.default_rng(1).standard_normal(70 * SR) * 3000).astype(np.int16)
    spans = split_at_pauses(w)
    assert all(b - a <= WINDOW_SECONDS * SR for a, b in spans) and spans[-1][1] == len(w)


def _fake():
    asr = BlackBearASR.__new__(BlackBearASR)
    asr.mlx_encoder = None
    calls = []
    asr._audio_embeddings = lambda wave, task: (task, len(wave))
    def decode(audio, instruction, max_new_tokens=448, answer=''):
        calls.append((audio, instruction))
        return NO_SPEECH if len(calls) == 2 else f'第{len(calls)}段。'
    asr._decode = decode
    return asr, calls


def test_long_transcribe_joins_windows_and_drops_no_speech():
    asr, calls = _fake()
    w, _ = _speech_with_pauses(70)
    text = asr.transcribe(w, sample_rate=SR)
    n = len(split_at_pauses(w))
    assert len(calls) == n >= 3
    assert text == ''.join(f'第{i}段。' for i in range(1, n + 1) if i != 2)
    pad = int(0.2 * SR)
    assert calls[0][0][1] == split_at_pauses(w)[0][1] + pad      # first window: padded at its end only


def test_short_transcribe_is_unchanged():
    asr, calls = _fake()
    assert asr.transcribe(np.zeros(5 * SR, dtype=np.int16), sample_rate=SR, hotwords=['台積電']) == '第1段。'
    assert calls == [(('asr_zh', 5 * SR), '請將這段語音逐字轉寫成文字。可能出現的詞：台積電。')]


def test_segments_with_per_window_hotwords():
    asr, calls = _fake()
    w, _ = _speech_with_pauses(40)
    segs = asr.segments(w, sample_rate=SR, hotwords={0: ['ACL'], 1: ['Ottawa']})
    assert [s['start'] for s in segs][0] == 0 and segs[-1]['end'] == 40
    assert calls[0][1].endswith('可能出現的詞：ACL。') and calls[1][1].endswith('可能出現的詞：Ottawa。')


def test_draft_on_long_audio_is_refused():
    asr, _ = _fake()
    with pytest.raises(ValueError):
        asr.transcribe(np.zeros(40 * SR, dtype=np.int16), sample_rate=SR, draft='草稿')


@pytest.mark.parametrize('words', [['25 度'], ['二十五度'], ['18歲'], ['ACL'] * 8])
def test_hotword_warnings(words):
    asr, _ = _fake()
    with pytest.warns(UserWarning):
        asr.transcribe(np.zeros(SR, dtype=np.int16), sample_rate=SR, hotwords=words)


def test_plain_hotwords_do_not_warn():
    asr, _ = _fake()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        asr.transcribe(np.zeros(SR, dtype=np.int16), sample_rate=SR, hotwords=['screw-home mechanism', '外翻', 'valgus', '一致性'])
