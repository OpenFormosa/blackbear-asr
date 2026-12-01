"""The acoustic encoder of BlackBear-ASR in MLX (Apple Silicon): the counterpart of ``decoder='mlx'``.

    asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr", decoder="mlx", encoder="mlx")

Why: on the PyTorch MPS backend every new input length makes the encoder keep another block of GPU memory that is never given
back (``torch.mps.empty_cache()`` does not return it), so a long-running process keeps growing (about 100 MB per new length in our measurements).  MLX keeps no
per-shape state, so with this encoder and ``decoder='mlx'`` the whole recognition stays off PyTorch MPS.

What runs where
    log-Mel front end   PyTorch on the CPU: the very ``BatchedFrontend`` of training/batched.py (resampling, rFFT, mel,
                        normalisation), so the features are bit-identical to those of the PyTorch encoder on the CPU
    encoder + bridge    MLX, float32 like the PyTorch reference (relative difference ~1e-6): training/batched.py's
                        causal_conv / block_forward / encoder_forward and bridge.AudioBridge
    instruction         InstructionConditioner stays in PyTorch and runs once per task when the model is loaded; its tokens
                        (and their read_key / read_value projections in every block) are cached as MLX arrays
    not ported          the neutral anchor and the CTC heads (inference only reads h12) and the adapter_only /
                        text_kv_cross_attention conditioning (this model is query_gated)

Attention is computed per tile of 512 queries against only the band of keys that tile can see (same chunk-causal rule and left
window as training/batched.attention_geometry), so memory and time grow with length x window instead of length^2.
"""
from __future__ import annotations

import gc
import math

import mlx.core as mx
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .training.batched import BatchedFrontend

QUERY_TILE = 512     # attention queries handled at once


def _array(t: torch.Tensor) -> mx.array:
    return mx.array(np.ascontiguousarray(t.detach().float().cpu().numpy()))


def _tiles(rep: np.ndarray, chunk: np.ndarray, window: int, tile: int):
    """attention_geometry for one recording in tiles: (a, b, lo, hi, allowed, delta) per tile of queries [a, b).

    Query i may read key j when chunk[j] <= chunk[i] and rep[j] >= rep[i] - window.  rep and chunk never decrease, so the keys of a
    tile lie in one contiguous band [lo, hi); inside the band the same rule is applied element by element."""
    tiles = []
    for a in range(0, len(rep), tile):
        b = min(a + tile, len(rep))
        lo = int(np.searchsorted(rep, rep[a] - window, side='left')); hi = int(np.searchsorted(chunk, chunk[b - 1], side='right'))
        q, k = rep[a:b, None], rep[None, lo:hi]
        allowed = (chunk[None, lo:hi] <= chunk[a:b, None]) & (k >= q - window)
        delta = np.where(allowed, np.abs(q - k), 0).astype(np.float32) / np.float32(24000)
        tiles.append((a, b, lo, hi, mx.array(allowed), mx.array(delta)))
    return tiles


class _Linear:
    def __init__(self, m: nn.Linear): self.w, self.b = _array(m.weight.T.contiguous()), _array(m.bias)      # w: [in, out]
    def __call__(self, x): return mx.addmm(self.b, x, self.w)


class _LayerNorm:
    def __init__(self, m: nn.LayerNorm): self.w, self.b, self.eps = _array(m.weight), _array(m.bias), m.eps
    def __call__(self, x): return mx.fast.layer_norm(x, self.w, self.b, self.eps)


class _CausalConv:
    """blocks.CausalConv: Conv1d with k - 1 zeros on the left.  Weights [out, in / groups, K] -> MLX [out, K, in / groups]."""
    def __init__(self, c):
        self.k, self.stride, self.groups = c.kernel, c.stride, c.conv.groups
        self.w, self.b = _array(c.conv.weight.permute(0, 2, 1)), _array(c.conv.bias)

    def __call__(self, x):
        return mx.conv1d(mx.pad(x, [(0, 0), (self.k - 1, 0), (0, 0)]), self.w, stride=self.stride, groups=self.groups) + self.b


class _Block:
    """blocks.ICEBlock in query_gated mode, eval (dropout is the identity)."""
    def __init__(self, b):
        self.heads, self.hd, self.window = b.heads, b.hd, b.window
        self.norms = [_LayerNorm(n) for n in b.norms]
        self.ff1, self.ff2 = (_Linear(b.ff1[0]), _Linear(b.ff1[3])), (_Linear(b.ff2[0]), _Linear(b.ff2[3]))
        for name in ('qkv', 'out', 'read_query', 'read_key', 'read_value', 'gamma', 'beta', 'gate', 'point_in', 'point_out'):
            setattr(self, name, _Linear(getattr(b, name)))
        self.depthwise = _CausalConv(b.depthwise)
        self.slope = _array(-F.softplus(b.relative_slope.float()))[:, None, None]      # [H, 1, 1]

    def _ff(self, ff, x):
        h = ff[0](x)
        return ff[1](h * mx.sigmoid(h))                                                  # Linear, SiLU, Linear

    def __call__(self, x, tk, tv, tiles):
        """x [1, L, D]; tk, tv: the instruction tokens of the task through read_key / read_value, [T, c]."""
        _, L, D = x.shape
        x = x + .5 * self._ff(self.ff1, self.norms[0](x)); n = self.norms[1](x)
        q, k, v = mx.split(self.qkv(n), 3, axis=-1)
        tq = self.read_query(n)
        condition = mx.softmax((tq @ tk.T) / math.sqrt(tq.shape[-1]), axis=-1) @ tv
        q = q * (1 + .1 * mx.tanh(self.gamma(condition))) + .1 * mx.tanh(self.beta(condition))
        q, k, v = (t.reshape(1, L, self.heads, self.hd).transpose(0, 2, 1, 3) for t in (q, k, v))
        out = [mx.fast.scaled_dot_product_attention(q[:, :, a:b], k[:, :, lo:hi], v[:, :, lo:hi], scale=self.hd ** -0.5,
                                                    mask=mx.where(allowed, delta * self.slope, float('-inf'))[None])
               for a, b, lo, hi, allowed, delta in tiles]
        attended = out[0] if len(out) == 1 else mx.concatenate(out, axis=2)
        x = x + self.out(attended.transpose(0, 2, 1, 3).reshape(1, L, D)) * (1 + .1 * mx.tanh(self.gate(condition)))
        a, b = mx.split(self.point_in(self.norms[2](x)), 2, axis=-1)                    # GLU
        conv = self.depthwise(a * mx.sigmoid(b))
        x = x + self.point_out(conv * mx.sigmoid(conv))
        x = x + .5 * self._ff(self.ff2, self.norms[3](x))
        return self.norms[4](x)


class MLXEncoder:
    """int16 16 kHz recording + task -> the 12.5 Hz audio embeddings Barbet reads (after the bridge, times its scale)."""

    def __init__(self, encoder, bridge, instruction_tokens: dict):
        """encoder: encoder.ICEEncoder, bridge: bridge.AudioBridge (loaded, CPU); instruction_tokens: task -> [T, conditioner_dim]
        tensor, the acoustic_tokens of the InstructionConditioner for that task (see from_core)."""
        cfg = encoder.config
        if cfg.conditioning != 'query_gated': raise NotImplementedError("the MLX encoder implements conditioning='query_gated' only")
        if cfg.lm_audio_rate != 12.5: raise NotImplementedError('the MLX encoder implements the 12.5 Hz audio rate only')
        self.frontend = BatchedFrontend(encoder.frontend)
        self.input_conv = _CausalConv(encoder.input_conv); self.down = [_CausalConv(c) for c in encoder.down]
        self.stages = [[_Block(b) for b in stage] for stage in encoder.stages]
        layers = bridge.layers
        self.norm, self.fc1, self.fc2 = _LayerNorm(layers[0]), _Linear(layers[1]), _Linear(layers[3])
        self.scale = _array(bridge.scale)
        self.lm_dim = layers[3].out_features
        # what the instruction contributes to every block does not depend on the audio: compute it once per task
        self._ins = {}
        for task, tokens in instruction_tokens.items():
            t = _array(tokens); self._ins[task] = [[(b.read_key(t), b.read_value(t)) for b in stage] for stage in self.stages]
        mx.eval([kv for per in self._ins.values() for stage in per for pair in stage for kv in pair])

    @classmethod
    def from_core(cls, core) -> 'MLXEncoder':
        """From a loaded training.twtrain.Core on the CPU in eval mode.  The instruction tokens of every task are computed here, once,
        with PyTorch (the conditioner is a transformer over Barbet's token embeddings)."""
        from .training.text import TASKS
        with torch.no_grad():
            tokens = {task: core.conditioner(text or '', controls).acoustic_tokens[0] for task, (text, controls) in TASKS.items()}
        return cls(core.encoder, core.bridge, tokens)

    def _bridge(self, h):
        h = self.fc1(self.norm(h))
        return self.fc2(.5 * h * (1 + mx.erf(h * (1 / math.sqrt(2.))))) * self.scale   # nn.GELU() (exact)

    def encode(self, wave: np.ndarray, task: str, source_rate: int = 16000, return_stages: bool = False):
        """wave: 1-D int16 array.  Returns an mx.array [1, n, lm_dim] (already evaluated), n = one per 80 ms (rounded up);
        return_stages=True: dict with the features h50 / h25 / h12 of the three stages and the bridge output 'audio'."""
        if task not in self._ins: raise KeyError(f'unknown task {task!r}; known: {sorted(self._ins)}')
        if not len(wave):
            audio = mx.zeros((1, 0, self.lm_dim)); return {'audio': audio} if return_stages else audio
        mel, plan = self.frontend(torch.from_numpy(wave)[None].float() / 32768., torch.tensor([len(wave)]), source_rate)
        f = self.input_conv(mx.array(mel.numpy())); stages = {}
        for i, stage in enumerate(self.stages):
            if i: f = self.down[i - 1](f)
            _, rep, chunk = plan.stage(2 << i)
            tiles = _tiles(rep[0].numpy(), chunk[0].numpy(), stage[0].window, QUERY_TILE)
            for block, (tk, tv) in zip(stage, self._ins[task][i]):
                f = block(f, tk, tv, tiles)
                mx.eval(f)                       # block by block: the intermediates of the whole graph never live at once
            stages[('h50', 'h25', 'h12')[i]] = f
        audio = self._bridge(f); mx.eval(audio)
        mx.clear_cache()      # MLX keeps freed buffers for reuse; recordings of ever-new lengths never fit them, so the cache would grow to MLX's huge default limit
        return {**stages, 'audio': audio} if return_stages else audio


def release_torch(core):
    """Drop the PyTorch encoder, bridge, conditioner, heads and Barbet's embedding table once MLX holds its own copies.
    Decoding only needs core.prefix / core.suffix / core.ice.tokenizer (kept); core.encode() is gone afterwards."""
    ice = core.ice
    for name in ('encoder', 'conditioner', 'bridge', 'heads'):
        for owner in (core, ice): setattr(owner, name, nn.Identity())
    core.aux = nn.ModuleDict(); core.frontend = None; ice.processor = None
    core._modules.pop('barbet', None); ice.barbet = nn.Identity()       # Core(lm='full') registers Barbet as a submodule
    gc.collect()
