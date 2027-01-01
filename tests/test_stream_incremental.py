"""stream() encodes each 640 ms once (#22): the incremental encoder against the batched encoder, on a small random model."""
import types
import numpy as np
import torch
from test_mlx_encoder import reference, speech_like, tiny_model

from blackbear_ice.api import CHUNK_SECONDS, SAMPLE_RATE, BlackBearASR, _forced_start, _IncrementalEncoder

STEP = int(CHUNK_SECONDS * SAMPLE_RATE)


def fake_core(seed=0):
    cfg, enc, bridge, tokens = tiny_model(seed)
    conditioner = lambda text, controls: types.SimpleNamespace(acoustic_tokens=tokens['a'][None])
    return types.SimpleNamespace(encoder=enc, bridge=bridge, conditioner=conditioner), bridge, enc, tokens['a']


def assert_close(a, ref, rel=2e-3):
    # float32 reference path vs the batched path: the resampler and attention are computed in a different order
    assert a.shape == ref.shape, (a.shape, ref.shape)
    assert np.abs(a - ref).max() <= rel * np.abs(ref).max()


def test_each_step_equals_re_encoding_the_prefix():
    core, bridge, enc, tok = fake_core()
    wave = speech_like(4.5); inc = _IncrementalEncoder(core, 'asr_zh', 'cpu')
    for k in range(1, len(wave) // STEP + 1):
        emb = inc.push(wave[(k - 1) * STEP:k * STEP]).numpy()
        _, ref = reference(enc, bridge, tok, wave[:k * STEP])
        assert_close(emb, ref)


def test_final_flush_equals_offline_encoding():
    core, bridge, enc, tok = fake_core(1)
    wave = speech_like(3.3); inc = _IncrementalEncoder(core, 'asr_zh', 'cpu')
    for i in range(0, len(wave), 3000): emb = inc.push(wave[i:i + 3000], final=i + 3000 >= len(wave))   # packets of any size
    _, ref = reference(enc, bridge, tok, wave)
    assert_close(emb.numpy(), ref)


def test_stream_decodes_from_the_committed_text():
    core, *_ = fake_core()
    asr = BlackBearASR.__new__(BlackBearASR)
    asr.core, asr.device, asr.mlx_encoder, asr.mlx_lm = core, torch.device('cpu'), None, None
    partials = iter(['今天', '今天天氣，', '今天天氣，很好', '今天天氣，很好我們', '今天天氣，很好我們去'])
    seen = []

    def decode(audio, instruction, max_new_tokens=448, answer=''):
        seen.append((audio.shape[1], answer))
        return next(partials, '今天天氣很好，我們走。')

    asr._decode = decode
    events = list(asr.stream(speech_like(5 * CHUNK_SECONDS + .2), sample_rate=SAMPLE_RATE, decoder_cache=False))
    assert [n for n, _ in seen[:5]] == [8, 16, 24, 32, 40]           # 12.5 Hz embeddings of all audio so far, one step at a time
    assert [a for _, a in seen[:5]] == ['', '', '', '', '今天天氣，']   # forced start: committed text up to its last punctuation mark
    assert seen[-1] == (seen[-1][0], '') and seen[-1][0] > 40     # the final transcript reads everything, nothing forced
    assert events[-1]['final'] == '今天天氣很好，我們走。'


def test_forced_start_stops_at_the_last_punctuation_mark():
    assert _forced_start('') == '' and _forced_start('今天天氣') == ''
    assert _forced_start('今天天氣，很好。我們去圖') == '今天天氣，很好。'
