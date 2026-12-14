"""MLX encoder against the PyTorch encoder, on a small randomly initialised model (no weights to download; needs mlx, i.e. Apple Silicon)."""
import importlib.util
import os

# Newer Apple GPUs run MLX float32 matmuls in TF32 by default, which differs from PyTorch float32 by ~1e-3 (relative) and
# fails the 1e-4 tolerance below.  This test checks the MLX port, not TF32 rounding, so compare in full float32.
# Set MLX_ENABLE_TF32=1 to run it with TF32 anyway.  Must be set before mlx is imported.
os.environ.setdefault('MLX_ENABLE_TF32', '0')
import numpy as np
import pytest
import torch
from blackbear_ice.config import ICEConfig
from blackbear_ice.training.batched import BatchedFrontend, attention_geometry, encoder_forward, frame_plan

mlx = pytest.mark.skipif(importlib.util.find_spec('mlx') is None, reason='needs mlx (Apple Silicon)')
RATE = 16000


def speech_like(seconds, rate=RATE, seed=0):
    t = np.arange(int(seconds * rate)) / rate; rng = np.random.default_rng(seed)
    wave = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((140, 280, 420, 840, 1700), 1)) * (.6 + .4 * np.sin(2 * np.pi * 3 * t))
    return ((wave + .05 * rng.standard_normal(len(t))) * 6000).astype(np.int16)


def tiny_model(seed=0, **kwargs):
    """encoder, bridge and instruction tokens with every parameter non-trivial (the gate / gamma / beta layers start at zero)"""
    from blackbear_ice.bridge import AudioBridge
    from blackbear_ice.encoder import ICEEncoder
    torch.manual_seed(seed)
    cfg = ICEConfig.tiny(left_windows_ms=[320, 640, 1280], **kwargs); enc, bridge = ICEEncoder(cfg), AudioBridge(cfg.model_dim, 48)
    with torch.no_grad():
        for p in [*enc.parameters(), *bridge.parameters()]: p.add_(.1 * torch.randn_like(p))
        bridge.scale.fill_(1.7)
    tokens = {'a': torch.randn(5, cfg.conditioner_dim), 'b': torch.randn(9, cfg.conditioner_dim)}
    return cfg, enc.eval(), bridge.eval(), tokens


@torch.no_grad()
def reference(enc, bridge, tokens, wave, rate=RATE):
    """h12 and the bridge output of the PyTorch batched path (what BlackBearASR._audio_embeddings computes) for one recording"""
    mel, plan = BatchedFrontend(enc.frontend)(torch.from_numpy(wave)[None].float() / 32768., torch.tensor([len(wave)]), rate)
    out = encoder_forward(enc, mel, plan, tokens[None], torch.ones(1, len(tokens), dtype=torch.bool))
    return out['h12'].numpy(), (bridge.layers(out['h12']) * bridge.scale).numpy()


def assert_close(a, ref, rel=1e-4):
    assert a.shape == ref.shape and np.abs(a - ref).max() <= rel * np.abs(ref).max()


@mlx
@pytest.mark.parametrize('tile', [4, 16, 512])
def test_encoder_matches_pytorch(tile, monkeypatch):
    from blackbear_ice import mlx_encoder
    monkeypatch.setattr(mlx_encoder, 'QUERY_TILE', tile)      # small tiles exercise the key bands; 512 is the real one
    cfg, enc, bridge, tokens = tiny_model()
    mlx_enc = mlx_encoder.MLXEncoder(enc, bridge, tokens)
    for seconds in (.3, 1., 4.1):
        wave = speech_like(seconds)
        for task in tokens:
            out = mlx_enc.encode(wave, task, return_stages=True); h12, audio = reference(enc, bridge, tokens[task], wave)
            assert_close(np.array(out['h12']), h12); assert_close(np.array(out['audio']), audio)
            assert np.array(mlx_enc.encode(wave, task)).shape == audio.shape


@mlx
def test_other_source_rate_and_silence():
    from blackbear_ice.mlx_encoder import MLXEncoder
    cfg, enc, bridge, tokens = tiny_model(seed=1); mlx_enc = MLXEncoder(enc, bridge, tokens)
    for wave, rate in ((speech_like(1.5, 24000), 24000), (speech_like(1.5, 48000), 48000), (np.zeros(RATE, np.int16), RATE)):
        assert_close(np.array(mlx_enc.encode(wave, 'a', rate)), reference(enc, bridge, tokens['a'], wave, rate)[1])


@mlx
def test_tiles_cover_exactly_the_attention_geometry():
    from blackbear_ice.mlx_encoder import _tiles
    for seconds, window_ms in ((3., 320), (5., 1280), (2., 40960)):
        plan = frame_plan(torch.tensor([int(seconds * RATE)]), RATE, ICEConfig.tiny())
        for stride in (2, 4, 8):
            _, rep, chunk = plan.stage(stride); window = window_ms * 24
            allowed, delta = attention_geometry(rep, chunk, window); allowed, delta = allowed[0, 0].numpy(), delta[0, 0].numpy()
            seen = np.zeros_like(allowed)
            for a, b, lo, hi, tile_allowed, tile_delta in _tiles(rep[0].numpy(), chunk[0].numpy(), window, 7):
                assert not allowed[a:b, :lo].any() and not allowed[a:b, hi:].any()      # nothing the tile cannot see is allowed
                assert (np.array(tile_allowed) == allowed[a:b, lo:hi]).all() and (np.array(tile_delta) == delta[a:b, lo:hi]).all()
                seen[a:b, lo:hi] = True
            assert seen[allowed].all()


@mlx
def test_unknown_task_and_empty_recording():
    from blackbear_ice.mlx_encoder import MLXEncoder
    cfg, enc, bridge, tokens = tiny_model(); mlx_enc = MLXEncoder(enc, bridge, tokens)
    with pytest.raises(KeyError): mlx_enc.encode(speech_like(1.), 'nope')
    assert tuple(mlx_enc.encode(np.zeros(0, np.int16), 'a').shape) == (1, 0, 48)


@mlx
def test_only_query_gated_is_implemented():
    from blackbear_ice.bridge import AudioBridge
    from blackbear_ice.encoder import ICEEncoder
    from blackbear_ice.mlx_encoder import MLXEncoder
    cfg = ICEConfig.tiny(conditioning='adapter_only')
    with pytest.raises(NotImplementedError): MLXEncoder(ICEEncoder(cfg), AudioBridge(cfg.model_dim, 48), {})


def test_encoder_argument_is_checked_before_anything_is_loaded():
    from blackbear_ice.api import BlackBearASR
    with pytest.raises(ValueError, match='needs decoder'): BlackBearASR.from_pretrained('no/such/model', encoder='mlx')
    with pytest.raises(ValueError, match='CPU'): BlackBearASR.from_pretrained('no/such/model', encoder='mlx', decoder='mlx', device='mps')
    with pytest.raises(ValueError, match='encoder must be'): BlackBearASR.from_pretrained('no/such/model', encoder='metal')
