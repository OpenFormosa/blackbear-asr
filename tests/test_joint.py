"""Joint decoding: which reading wins, when the helper is asked, and what the options refuse."""
import types

import numpy as np
import pytest
import torch

import blackbear_ice.joint as joint
from blackbear_ice.api import NO_SPEECH, SAMPLE_RATE, BlackBearASR
from blackbear_ice.joint import CTC_FLOOR, Reading, choose, ctc_scores

WAVE = np.zeros(SAMPLE_RATE, dtype=np.int16)


def _reading(text, per_token, n=10, prior=-30., ctc=-10.):
    return Reading(text + '。', text, per_token * n, prior, ctc, n, n)


def _asr(monkeypatch, *found):
    asr = BlackBearASR.__new__(BlackBearASR)
    asr.core, asr.device, asr.mlx_lm, asr.mlx_encoder, asr.ctc_tokenizer = None, torch.device('cpu'), None, None, object()
    monkeypatch.setattr(joint, 'readings', lambda *a, **k: list(found))
    return asr


def test_ctc_and_prior_can_overrule_barbet():
    a, b = _reading('他很好', -.10, ctc=-30.), _reading('她很好', -.12, ctc=-5.)
    best, doubt, unsure = choose([a, b])
    assert best is b and doubt == pytest.approx(.10) and not unsure      # doubt is that of Barbet's own favourite


def test_latin_letters_need_more_doubt():
    assert choose([_reading('今天天氣很好', -.5)])[2]
    assert not choose([_reading('我們用 CNN 來做', -.5)])[2]
    assert choose([_reading('B hard', -1.5)])[2]


def test_ctc_scores_match_the_definition_and_have_a_floor():
    p = torch.tensor([[.6, .4], [.5, .5]]).log()       # blank, one symbol; two frames
    one, empty, impossible = ctc_scores(p, [[1], [], [1, 1]])
    assert one == pytest.approx(np.log(.4 * .5 + .4 * .5 + .6 * .5)) and empty == pytest.approx(np.log(.3)) and impossible == CTC_FLOOR


def test_helper_is_asked_only_when_barbet_is_unsure(monkeypatch):
    asked = []
    def helper(wave): asked.append(len(wave)); return '每天晚上來這裡。'
    seg = _asr(monkeypatch, _reading('今天天氣很好', -.05)).segments(WAVE, SAMPLE_RATE, helper=helper)[0]
    assert (seg['text'], seg['helped'], seg['doubt'], asked) == ('今天天氣很好。', False, .05, [])
    seg = _asr(monkeypatch, _reading('不然他明天來接你', -.9)).segments(WAVE, SAMPLE_RATE, helper=helper)[0]
    assert (seg['text'], seg['helped'], asked) == ('每天晚上來這裡。', True, [SAMPLE_RATE])
    assert _asr(monkeypatch, _reading('不然他明天來接你', -.9)).transcribe(WAVE, SAMPLE_RATE, joint=True) == '不然他明天來接你。'


def test_no_speech_is_final(monkeypatch):
    """the scores would prefer noise words, and the helper would write something: neither may see a recording without speech"""
    real = joint.readings
    asr = _asr(monkeypatch)
    n50, n12 = torch.tensor([50]), torch.tensor([12])
    bridge = types.SimpleNamespace(layers=lambda h: h, scale=1.)
    asr.core = types.SimpleNamespace(encode=lambda *a: dict(h12=torch.zeros(1, 12, 4), n12=n12, h50=torch.zeros(1, 50, 4), n50=n50), bridge=bridge, heads=types.SimpleNamespace(ctc=lambda h: h))
    monkeypatch.setattr(joint, 'readings', real)
    monkeypatch.setattr(joint, 'beam_search', lambda *a, **k: [NO_SPEECH])
    monkeypatch.setattr(joint, 'lm_scores', lambda *a: pytest.fail('scored a recording without speech'))
    seg = asr.segments(WAVE, SAMPLE_RATE, helper=lambda w: pytest.fail('asked about a recording without speech'), punctuation=False)[0]
    assert seg['text'] == NO_SPEECH == joint.NO_SPEECH and not seg['helped']


def test_empty_answer_keeps_barbets_text(monkeypatch):
    assert _asr(monkeypatch, _reading('不然', -.9)).transcribe(WAVE, SAMPLE_RATE, helper=lambda w: '') == '不然。'


def test_punctuation_off(monkeypatch):
    assert _asr(monkeypatch, _reading('好', -.9)).transcribe(WAVE, SAMPLE_RATE, helper=lambda w: '早安，你好。', punctuation=False) == '早安你好'


def test_unsupported_options_are_refused(monkeypatch):
    asr = _asr(monkeypatch, _reading('好', -.1))
    for kw in (dict(language='nan'), dict(hotwords=['台積電']), dict(draft='好'), dict(json_output=True), dict(instruction='寫字。')):
        with pytest.raises(ValueError, match='joint'): asr.transcribe(WAVE, SAMPLE_RATE, joint=True, **kw)
    asr.mlx_lm = object()
    with pytest.raises(ValueError, match='torch'): asr.transcribe(WAVE, SAMPLE_RATE, joint=True)
    asr.mlx_lm = None; asr.ctc_tokenizer = None
    with pytest.raises(ValueError, match='acoustic_tokenizer'): asr.transcribe(WAVE, SAMPLE_RATE, joint=True)
