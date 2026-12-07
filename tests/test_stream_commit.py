"""stream(): committed text advances when partials only disagree on punctuation or width (#23)."""
import numpy as np

from blackbear_ice.api import CHUNK_SECONDS, SAMPLE_RATE, BlackBearASR, _extend_committed


def test_punctuation_change_does_not_stall():
    # the old exact common prefix of these two is only "今天天氣很好"
    c = _extend_committed('', '今天天氣很好，我們去', '今天天氣很好。我們去公園')
    assert c == '今天天氣很好。我們去'


def test_width_and_case_are_ignored():
    assert _extend_committed('', 'AI 模型,很快', 'ＡＩ模型，很快樂') == 'ＡＩ模型，很快'


def test_committed_is_never_rewritten():
    c = _extend_committed('今天天氣很好，', '今天天氣很好。我們去', '今天天氣很好。我們去公園')
    assert c.startswith('今天天氣很好，') and c == '今天天氣很好，我們去'
    # a changed word in the committed part: nothing is added
    assert _extend_committed('說話人是', '說話者是老師', '說話者是老師們') == '說話人是'


def test_no_agreement_beyond_committed():
    assert _extend_committed('你好', '你好嗎', '你好啊') == '你好'
    assert _extend_committed('', '', '你好') == ''


def _fake(partials, final):
    asr = BlackBearASR.__new__(BlackBearASR)
    seq = iter(partials)
    asr._audio_embeddings = lambda wave, task: None
    asr.mlx_encoder = None
    asr._decode = lambda audio, instruction, max_new_tokens=448, answer='': next(seq, final)
    return asr


def test_stream_keeps_advancing_and_only_appends():
    partials = ['今天', '今天天氣，', '今天天氣。很好', '今天天氣，很好我們', '今天天氣。很好，我們去公園']
    asr = _fake(partials, '今天天氣很好，我們去公園。')
    wave = np.zeros(int(CHUNK_SECONDS * SAMPLE_RATE) * len(partials), dtype=np.int16)
    events = list(asr.stream(wave, sample_rate=SAMPLE_RATE, incremental=False))
    committed = [e['committed'] for e in events[:-1]]
    assert committed == ['', '今天', '今天天氣', '今天天氣，很好', '今天天氣，很好，我們']
    for a, b in zip(committed, committed[1:]):
        assert b.startswith(a)
    assert events[-1]['final'] == '今天天氣很好，我們去公園。'
