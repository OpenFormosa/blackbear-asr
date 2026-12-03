"""The cut model reproduces the BlackBear-ASR encoder + CTC head (random weights, small config), and streaming = offline.
Needs blackbear-asr importable (pip install -e ../blackbear-asr or PYTHONPATH=../blackbear-asr/src)."""
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from blackbear_flash.model import FlashConfig, FlashModel  # noqa: E402
from blackbear_flash.api import BlackBearFlash  # noqa: E402

ice = pytest.importorskip('blackbear_ice')


def small(stages):
    from blackbear_ice.config import ICEConfig
    e = ICEConfig(model_dim=64, attention_heads=4, ffn_hidden=128, blocks_per_stage=[2, 1, 1], conditioner_dim=32, conditioner_heads=4,
                  conditioner_layers=1, conditioner_ffn=64, dropout=0., acoustic_vocab_size=50)
    f = FlashConfig(model_dim=64, attention_heads=4, ffn_hidden=128, blocks_per_stage=e.blocks_per_stage[:stages],
                    left_windows_ms=e.left_windows_ms[:stages], conditioner_dim=32, vocab_size=50)
    return e, f


def build(stages, seed=0):
    from blackbear_ice.encoder import ICEEncoder
    torch.manual_seed(seed); e, f = small(stages); enc = ICEEncoder(e).eval(); head = torch.nn.Linear(64, 50)
    with torch.no_grad():
        for p in enc.parameters(): p.add_(0.05 * torch.randn_like(p))      # gamma / beta / gate start at zero; make them matter
    state = {k: v for k, v in enc.state_dict().items() if k.startswith('input_conv.') or (k.startswith('stages.') and int(k.split('.')[1]) < stages
             and '.text_residual.' not in k) or (k.startswith('down.') and int(k.split('.')[1]) < stages - 1)}
    state.update({'ctc.weight': head.weight, 'ctc.bias': head.bias})
    flash = FlashModel(f); flash.load_state_dict(state, strict=True); flash.eval()
    prompt = torch.randn(7, 32); flash.prompts = {'zh': prompt}
    return enc, head, flash, prompt


@pytest.mark.parametrize('stages', [1, 2, 3])
def test_matches_full_encoder(stages):
    from blackbear_ice.training.batched import BatchedFrontend, encoder_forward
    enc, head, flash, prompt = build(stages)
    rng = np.random.default_rng(1); lens = [16000 * 3 + 123, 16000 * 5]
    wave = torch.zeros(2, max(lens))
    for i, n in enumerate(lens): wave[i, :n] = torch.from_numpy(rng.uniform(-.3, .3, n).astype(np.float32))
    n = torch.tensor(lens)
    with torch.no_grad():
        mel, plan = BatchedFrontend(enc.frontend)(wave, n, 16000)
        ins = prompt[None].expand(2, -1, -1); mask = torch.ones(2, 7, dtype=torch.bool)
        out = encoder_forward(enc, mel, plan, ins, mask)
        key = ('h50', 'h25', 'h12')[stages - 1]; ref = head(out[key])
        got, ln = flash(wave, n, 16000, ['zh', 'zh'])
    for i in range(2):
        k = int(ln[i]); assert k == int(out['n' + key[1:]][i])
        torch.testing.assert_close(got[i, :k], ref[i, :k], atol=1e-4, rtol=1e-4)


class _Tok:
    def decode(self, ids, skip_special_tokens=True): return ' '.join(map(str, ids))


@pytest.mark.parametrize('context', [None, 4.0])
def test_stream_equals_offline(context):
    _, _, flash, _ = build(1)
    asr = BlackBearFlash(flash, _Tok(), 'cpu')
    rng = np.random.default_rng(2); wave = (rng.uniform(-.3, .3, 16000 * 9 + 777) * 32767).astype(np.int16)
    offline = asr.transcribe(wave, 16000)
    events = list(asr.stream(wave, 16000, context_seconds=context))
    assert events[-1]['final'] and events[-1]['text'] == offline
    for a, b in zip(events, events[1:]): assert b['text'].startswith(a['text'])     # never revised
