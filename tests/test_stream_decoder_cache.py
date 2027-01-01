"""stream() keeps the decoder state over the audio (#35): cached steps against reading everything again, on small random models.

The toy model follows the cache rules of Barbet (attention buffers that grow by doubling and are written in place, convolution and SSM
states that are replaced).  To run the same tests on the real modeling code with random weights, point BLACKBEAR_BARBET at the
barbet/ folder of a downloaded release; without it those cases are skipped."""
import os
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from test_mlx_encoder import speech_like, tiny_model

from blackbear_ice.api import CHUNK_SECONDS, SAMPLE_RATE, STREAM, BlackBearASR
from blackbear_ice.barbet_cache_adapter import BarbetCacheAdapter
from blackbear_ice.stream_decoder import StreamDecoder

DIM, VOCAB = 48, 40      # DIM: output width of the tiny audio bridge


class ToyCache:
    def __init__(self):
        self.key_cache = [None]; self.value_cache = [None]; self._key_cache_storage = [None]; self._value_cache_storage = [None]
        self.conv_cache = [None]; self.ssm_cache = [None]; self.seen_tokens = 0

    def append(self, name, new):
        tensors, backing = getattr(self, f'{name}_cache'), getattr(self, f'_{name}_cache_storage')
        used = 0 if tensors[0] is None else tensors[0].shape[2]; need = used + new.shape[2]
        if backing[0] is None or backing[0].shape[2] < need:
            grown = new.new_full((1, 1, 1 << (need - 1).bit_length(), new.shape[3]), float('nan'))
            if used: grown[:, :, :used] = tensors[0]
            backing[0] = grown
        backing[0][:, :, used:need] = new; tensors[0] = backing[0][:, :, :need]
        return tensors[0]


class ToyModel(torch.nn.Module):
    """one attention layer, one causal convolution over 2 inputs, one recurrent state"""

    def __init__(self):
        super().__init__(); self.embed_tokens = torch.nn.Embedding(VOCAB, DIM)
        self.q, self.k, self.v, self.b = (torch.nn.Linear(DIM, DIM, bias=False) for _ in range(4))

    def forward(self, inputs_embeds, past_key_values=None, **_):
        c = past_key_values or ToyCache(); x = inputs_embeds; n = x.shape[1]; past = c.seen_tokens
        keys, values = c.append('key', self.k(x)[:, None]), c.append('value', self.v(x)[:, None])
        mask = torch.arange(past + n)[None] <= torch.arange(past, past + n)[:, None]
        score = (self.q(x)[:, None] @ keys.transpose(-1, -2)).masked_fill(~mask, -torch.inf)
        x = x + (score.softmax(-1) @ values)[:, 0]
        last = c.conv_cache[0] if past else x.new_zeros(1, 1, DIM)
        mixed = x + .5 * torch.cat([last, x[:, :-1]], 1); c.conv_cache[0] = x[:, -1:].clone()
        state = c.ssm_cache[0] if past else x.new_zeros(1, DIM); out = []
        for i in range(n): state = .9 * state + torch.tanh(self.b(mixed[:, i])); out.append(state)
        c.ssm_cache[0] = state; c.seen_tokens = past + n
        return types.SimpleNamespace(last_hidden_state=mixed + torch.stack(out, 1), past_key_values=c)


def barbet_model():
    folder = os.environ.get('BLACKBEAR_BARBET')
    if not folder: pytest.skip('set BLACKBEAR_BARBET to the barbet/ folder of a release')
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    cls = get_class_from_dynamic_module('modeling_barbet.BarbetForCausalLM', str(Path(folder).resolve()), local_files_only=True)
    cfg = cls.config_class.from_pretrained(folder, local_files_only=True)
    cfg.vocab_size, cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = VOCAB, DIM, 64, 4
    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.mamba_d_state = 4, 2, 16, 8
    cfg.global_attention_layers, cfg.mamba_layers = [0, 2], [1, 3]
    cfg.pad_token_id = cfg.bos_token_id = cfg.eos_token_id = None
    return cls(cfg)


def make_asr(kind, seed=0):
    torch.manual_seed(seed)
    if kind == 'toy': lm = torch.nn.Module(); lm.model = ToyModel(); lm.lm_head = torch.nn.Linear(DIM, VOCAB, bias=False)
    else: lm = barbet_model()
    with torch.no_grad():
        for p in lm.parameters(): p.copy_(.3 * torch.randn_like(p))
    lm = lm.double().eval().requires_grad_(False)      # float64: a different split of the same computation must not flip an argmax
    cfg, enc, bridge, tokens = tiny_model(seed)

    class Tokenizer:
        eos_token_id = 7
        def __len__(self): return VOCAB
        def encode(self, text, add_special_tokens=False): return [ord(c) - 0x4e00 for c in text]
        def decode(self, ids, skip_special_tokens=True): return ''.join(chr(0x4e00 + i) for i in ids)

    asr = BlackBearASR.__new__(BlackBearASR); asr.device = torch.device('cpu'); asr.mlx_encoder = asr.mlx_lm = None
    asr.core = types.SimpleNamespace(encoder=enc, bridge=bridge, suffix=[3, 4], prefix=lambda text: [1, 2, len(text) % VOCAB],
                                     conditioner=lambda text, controls: types.SimpleNamespace(acoustic_tokens=tokens['a'][None]),
                                     ice=types.SimpleNamespace(barbet=lm, tokenizer=Tokenizer()))
    return asr


both = pytest.mark.parametrize('kind', ['toy', 'barbet'])


def state(cache):
    return [None if t is None else t.clone() for name in ('key_cache', 'value_cache', 'conv_cache', 'ssm_cache') for t in getattr(cache, name)]


def same(a, b, tol=0.):
    return all((x is None and y is None) or (x.shape == y.shape and (x - y).abs().max() <= tol) for x, y in zip(a, b, strict=True))


@both
def test_state_after_many_steps_equals_reading_everything_once(kind):
    asr = make_asr(kind); audio = torch.randn(1, 83, DIM)
    steps = StreamDecoder(asr, STREAM); once = StreamDecoder(asr, STREAM); once.feed(audio)
    for i in range(0, 83, 8):
        steps.feed(audio[:, i:i + 8]); steps.partial(20)      # a partial after every step must leave no trace
    assert steps.cache.seen_tokens == once.cache.seen_tokens == 86
    assert same(state(steps.cache), state(once.cache), 1e-9)


@both
def test_partial_equals_decode_and_leaves_the_state_alone(kind):
    asr = make_asr(kind, 1); audio = torch.randn(1, 150, DIM); dec = StreamDecoder(asr, STREAM)
    texts = []
    for i in range(0, 150, 8):
        dec.feed(audio[:, i:i + 8]); before = state(dec.cache)
        for answer in ('', '一丁'):                            # two branches in turn from the same state
            text = dec.partial(24, answer=answer); texts.append(text)
            assert text == asr._decode(audio[:, :i + 8], STREAM, 24, answer=answer)
        assert same(state(dec.cache), before)
    assert len(set(texts)) > 5      # the random model does write different things, so the comparison means something


@both
def test_stream_events_are_the_same_with_and_without_the_cache(kind):
    asr = make_asr(kind, 2); wave = speech_like(8 * CHUNK_SECONDS + .3)
    new, old = (list(asr.stream(wave, sample_rate=SAMPLE_RATE, decoder_cache=c)) for c in (True, False))
    assert len(new) == 9 and new == old


@both
def test_a_step_reads_only_the_new_audio(kind):
    asr = make_asr(kind); model = asr.core.ice.barbet.model; lengths = []; forward = model.forward
    model.forward = lambda *a, **k: (lengths.append(k['inputs_embeds'].shape[1]), forward(*a, **k))[1]
    dec = StreamDecoder(asr, STREAM)
    for _ in range(20):
        lengths.clear(); dec.feed(torch.randn(1, 8, DIM)); dec.partial(5)
        assert lengths[0] in (8, 11) and lengths[1] == 2 and all(n == 1 for n in lengths[2:])      # 11: with the 3 instruction tokens


def test_branch_shares_the_buffers_and_reserve_keeps_the_content():
    asr = make_asr('toy'); dec = StreamDecoder(asr, STREAM); dec.feed(torch.randn(1, 60, DIM)); cache = dec.cache; before = state(cache)
    BarbetCacheAdapter.reserve(cache, 100); assert same(state(cache), before)
    buffer = cache._key_cache_storage[0]; assert buffer.shape[2] == 256
    BarbetCacheAdapter.reserve(cache, 100); assert cache._key_cache_storage[0] is buffer      # large enough already
    branch = BarbetCacheAdapter.branch(cache)
    branch.conv_cache[0].fill_(9.); branch.ssm_cache[0].fill_(9.)      # a kernel may write these in place
    asr.core.ice.barbet.model(inputs_embeds=torch.randn(1, 100, DIM).double(), past_key_values=branch)
    assert branch.seen_tokens == 163 and cache.seen_tokens == 63 and branch._key_cache_storage[0] is buffer
    assert same(state(cache), before)
