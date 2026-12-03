"""BlackBear-Flash-ASR: the streaming acoustic encoder of BlackBear-ASR with its CTC head, without the language model.

The layers, their parameter names and the arithmetic are those of BlackBear-ASR (github.com/OpenFormosa/blackbear-asr,
src/blackbear_ice/blocks.py, training/batched.py).  What changes:
  * only the first `len(blocks_per_stage)` encoder stages are kept, with the CTC head on the last of them;
  * the instruction that conditions the encoder is a fixed tensor per language, computed once at export time from the
    BlackBear-ASR instruction encoder (so the Barbet vocabulary table and the language model are not needed);
  * decoding is greedy CTC: no autoregressive loop, every 20 ms frame is decided in one pass.
The encoder is chunk-causal (640 ms chunks, no look-ahead), so text emitted for finished chunks never changes.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

BIG = 1 << 40
RADIUS = 16


@dataclass
class FlashConfig:
    model_dim: int = 640
    attention_heads: int = 10
    ffn_hidden: int = 2560
    blocks_per_stage: list[int] = field(default_factory=lambda: [4])
    left_windows_ms: list[int] = field(default_factory=lambda: [2560])
    conditioner_dim: int = 384
    sample_rate: int = 24000
    n_mels: int = 128
    win_length: int = 600
    hop_length: int = 240
    chunk_ms: int = 640
    vocab_size: int = 8192

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self):
        return asdict(self)

    @property
    def frame_seconds(self):
        """duration of one output frame: 20 ms after one stage, then x2 per further stage"""
        return self.hop_length * 2 ** len(self.blocks_per_stage) / self.sample_rate


# ---------------------------------------------------------------------------------------------- front end (log-Mel)
@dataclass
class FramePlan:
    n_out: torch.Tensor
    n_frames: torch.Tensor
    rep_end: torch.Tensor
    chunk: torch.Tensor

    def stage(self, stride):
        n = self.n_frames
        for _ in range(int(math.log2(stride))): n = (n + 1) // 2
        return n, self.rep_end[:, ::stride], self.chunk[:, ::stride]


def frame_plan(n_src, source_rate, cfg):
    dst = cfg.sample_rate; win, hop = cfg.win_length, cfg.hop_length
    n_src = n_src.long()
    n_out = (n_src * dst + source_rate - 1) // source_rate
    n_full = (torch.div(n_out - win, hop, rounding_mode='floor') + 1).clamp_min(0)
    n_frames = torch.where(n_out > 0, n_full + 1, torch.zeros_like(n_out))
    k = torch.arange(int(n_frames.max()), device=n_src.device)[None]
    start = k * hop; end = torch.minimum(start + win, n_out[:, None]); valid = k < n_frames[:, None]
    complete = (end - start) == win
    if source_rate != dst:
        center = ((end - 1).clamp_min(0) * source_rate) // dst
        avail = (torch.minimum(center + RADIUS + 1, n_src[:, None]) * dst + source_rate - 1) // source_rate
        eof = ~complete | (center + RADIUS + 1 > n_src[:, None])
    else:
        avail = end; eof = ~complete
    step = cfg.chunk_ms * 24
    regular = ~eof & (avail <= (n_out[:, None] // step) * step)
    chunk = torch.where(regular, (avail + step - 1) // step, n_out[:, None] // step + 1)
    big = torch.full_like(end, BIG)
    return FramePlan(n_out, n_frames, torch.where(valid, end, big), torch.where(valid, chunk, big))


def polyphase_kernel(source_rate, target_rate, device=None):
    g = math.gcd(source_rate, target_rate); p, q = source_rate // g, target_rate // g
    cutoff = 0.95 * min(1., target_rate / source_rate)
    off = torch.arange(-RADIUS + 1, RADIUS + 1, dtype=torch.float64)
    shifts = [(r * p) // q for r in range(q)]
    kernel = torch.zeros(q, RADIUS * 2 + max(shifts), dtype=torch.float64)
    for r in range(q):
        pos = torch.tensor(float(r) * source_rate / target_rate, dtype=torch.float64)
        d = (pos - torch.floor(pos)) - off
        w = cutoff * torch.sinc(d * cutoff) * (.5 + .5 * torch.cos(math.pi * d / RADIUS)); w = w * (d.abs() < RADIUS); w = w / w.sum()
        kernel[r, shifts[r]:shifts[r] + 2 * RADIUS] = w
    return kernel.float().to(device)[:, None], p, q


class FrontEnd(nn.Module):
    """wave [B,N] float in [-1,1] (zero padded), n_src [B] -> log-Mel [B,F,n_mels] + FramePlan (fixed, no parameters)."""
    def __init__(self, cfg):
        super().__init__(); self.cfg = cfg; self._kernels = {}
        self.register_buffer('window', torch.hann_window(cfg.win_length, dtype=torch.float32), persistent=False)
        hz = torch.arange(cfg.win_length // 2 + 1).float() * cfg.sample_rate / cfg.win_length
        mel_max = 2595 * math.log10(1 + (cfg.sample_rate / 2) / 700)
        m = torch.linspace(0, mel_max, cfg.n_mels + 2); points = 700 * (10 ** (m / 2595) - 1)
        filters = torch.minimum((hz[:, None] - points[:-2]) / (points[1:-1] - points[:-2]),
                                (points[2:] - hz[:, None]) / (points[2:] - points[1:-1])).clamp_min(0)
        self.register_buffer('mel_filters', filters, persistent=False)

    def resample(self, wave, source_rate, n_out):
        dst = self.cfg.sample_rate
        if source_rate == dst: return wave
        key = (source_rate, wave.device)
        if key not in self._kernels: self._kernels[key] = polyphase_kernel(source_rate, dst, wave.device)
        kernel, p, q = self._kernels[key]
        m = -(-int(n_out.max()) // q); need = p * (m - 1) + kernel.shape[-1]
        x = F.pad(wave, (RADIUS - 1, max(0, need - wave.shape[1] - (RADIUS - 1))))
        y = F.conv1d(x[:, None], kernel, stride=p)[:, :, :m]
        return y.transpose(1, 2).reshape(wave.shape[0], -1)

    @torch.no_grad()
    def forward(self, wave, n_src, source_rate):
        cfg = self.cfg; win, hop = cfg.win_length, cfg.hop_length
        with torch.autocast(device_type=wave.device.type, enabled=False):
            wave = wave.float() * (torch.arange(wave.shape[1], device=wave.device)[None] < n_src[:, None])
            plan = frame_plan(n_src, source_rate, cfg)
            y = self.resample(wave, source_rate, plan.n_out)
            total = (int(plan.n_frames.max()) - 1) * hop + win
            y = F.pad(y, (0, max(0, total - y.shape[1])))[:, :total]
            y = y * (torch.arange(total, device=y.device)[None] < plan.n_out[:, None])
            frames = y.unfold(1, win, hop)
            power = torch.fft.rfft(frames * self.window.float(), n=win).abs().square()
            mel = (power @ self.mel_filters.float()).clamp_min(1e-10).log()
            mel = (mel - mel.mean(-1, keepdim=True)) / mel.std(-1, keepdim=True, unbiased=False).clamp_min(1e-5)
            mel = mel * (plan.rep_end < BIG)[:, :, None]
        return mel, plan


# ---------------------------------------------------------------------------------------------- encoder
class CausalConv(nn.Module):
    """Same parameter layout as blackbear_ice.blocks.CausalConv (the weights sit under `.conv`)."""
    def __init__(self, in_dim, out_dim, kernel, groups=1):
        super().__init__(); self.conv = nn.Conv1d(in_dim, out_dim, kernel, groups=groups)

    def forward(self, x, stride=1):
        k = self.conv.kernel_size[0]
        return F.conv1d(F.pad(x.transpose(1, 2), (k - 1, 0)), self.conv.weight, self.conv.bias, stride=stride,
                        groups=self.conv.groups).transpose(1, 2)


def attention_geometry(rep_end, chunk, window):
    q_t, k_t = rep_end[:, :, None], rep_end[:, None, :]
    allowed = (chunk[:, None, :] <= chunk[:, :, None]) & (k_t >= q_t - window)
    delta = torch.where(allowed, (q_t - k_t).abs(), torch.zeros_like(q_t)).float() / 24000
    return allowed[:, None], delta[:, None]


class Block(nn.Module):
    """blackbear_ice.blocks.ICEBlock with query-gated instruction conditioning (the parts it uses)."""
    def __init__(self, cfg, stage):
        super().__init__(); d = cfg.model_dim; c = cfg.conditioner_dim
        self.heads = cfg.attention_heads; self.hd = d // self.heads
        self.window = cfg.left_windows_ms[stage] * cfg.sample_rate // 1000
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(5)])
        def ffn(): return nn.Sequential(nn.Linear(d, cfg.ffn_hidden), nn.SiLU(), nn.Dropout(0.), nn.Linear(cfg.ffn_hidden, d), nn.Dropout(0.))
        self.ff1 = ffn(); self.ff2 = ffn(); self.qkv = nn.Linear(d, 3 * d); self.out = nn.Linear(d, d)
        self.read_query = nn.Linear(d, c); self.read_key = nn.Linear(c, c); self.read_value = nn.Linear(c, c)
        self.gamma = nn.Linear(c, d); self.beta = nn.Linear(c, d); self.gate = nn.Linear(c, 1)
        self.relative_slope = nn.Parameter(torch.zeros(self.heads))
        self.point_in = nn.Linear(d, 2 * d); self.depthwise = CausalConv(d, d, 31, groups=d); self.point_out = nn.Linear(d, d)
        self.drop = nn.Dropout(0.)

    def forward(self, x, ins, ins_mask, allowed, delta):
        x = x + .5 * self.ff1(self.norms[0](x)); n = self.norms[1](x)
        q, k, v = self.qkv(n).chunk(3, -1)
        tq = self.read_query(n); tk = self.read_key(ins); tv = self.read_value(ins)
        w = (tq @ tk.transpose(-1, -2) / math.sqrt(tq.shape[-1])).masked_fill(~ins_mask[:, None], float('-inf')).softmax(-1)
        condition = w @ tv
        q = q * (1 + .1 * self.gamma(condition).tanh()) + .1 * self.beta(condition).tanh()
        B, L, _ = x.shape
        def heads(t): return t.view(B, L, self.heads, self.hd).transpose(1, 2)
        bias = (-F.softplus(self.relative_slope.float())[None, :, None, None] * delta).masked_fill(~allowed, float('-inf'))
        attended = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), attn_mask=bias.to(q.dtype))
        branch = self.out(attended.transpose(1, 2).reshape(B, L, -1)) * (1 + .1 * self.gate(condition).tanh())
        x = x + self.drop(branch)
        conv = self.depthwise(F.glu(self.point_in(self.norms[2](x)), dim=-1))
        x = x + self.drop(self.point_out(F.silu(conv)))
        x = x + .5 * self.ff2(self.norms[3](x))
        return self.norms[4](x)


class FlashModel(nn.Module):
    """log-Mel -> stride-2 conv -> encoder stages (stride 2 between stages) -> CTC logits."""
    def __init__(self, cfg: FlashConfig):
        super().__init__(); self.config = cfg; d = cfg.model_dim
        self.frontend = FrontEnd(cfg)
        self.input_conv = CausalConv(cfg.n_mels, d, 5)
        self.stages = nn.ModuleList([nn.ModuleList([Block(cfg, i) for _ in range(n)]) for i, n in enumerate(cfg.blocks_per_stage)])
        self.down = nn.ModuleList([CausalConv(d, d, 5) for _ in range(len(cfg.blocks_per_stage) - 1)])
        self.ctc = nn.Linear(d, cfg.vocab_size)
        self.prompts = {}            # language -> [T, conditioner_dim] fixed instruction tokens (loaded with the weights)

    def prompt_batch(self, languages, device, dtype):
        rows = [self.prompts[l] for l in languages]; width = max(r.shape[0] for r in rows)
        ins = torch.zeros(len(rows), width, self.config.conditioner_dim, device=device, dtype=dtype)
        mask = torch.zeros(len(rows), width, dtype=torch.bool, device=device)
        for i, r in enumerate(rows): ins[i, :r.shape[0]] = r.to(device, dtype); mask[i, :r.shape[0]] = True
        return ins, mask

    def forward(self, wave, n_src, source_rate, languages, return_chunks=False):
        """wave [B,N] float in [-1,1], n_src [B] valid samples -> (logits [B,L,V], lengths [B][, streaming chunk of each frame [B,L]])"""
        mel, plan = self.frontend(wave, n_src, source_rate)
        f = self.input_conv(mel.to(self.input_conv.conv.weight.dtype), stride=2)
        ins, mask = self.prompt_batch(languages, f.device, f.dtype)
        n = None
        for i, stage in enumerate(self.stages):
            if i: f = self.down[i - 1](f, stride=2)
            n, rep, chunk = plan.stage(2 << i)
            allowed, delta = attention_geometry(rep, chunk, stage[0].window)
            for block in stage: f = block(f, ins, mask, allowed, delta)
        logits = self.ctc(f)
        return (logits, n, chunk[:, :logits.shape[1]]) if return_chunks else (logits, n)

    # ------------------------------------------------------------------ weights
    def load_flash(self, path):
        from safetensors.torch import load_file
        state = load_file(str(path))
        self.prompts = {k[len('prompt.'):]: v.float() for k, v in state.items() if k.startswith('prompt.')}
        weights = {k: v for k, v in state.items() if not k.startswith('prompt.')}
        missing, unexpected = self.load_state_dict(weights, strict=False)
        if missing or unexpected: raise ValueError(f'weights do not match the config: missing {missing[:5]}, unexpected {unexpected[:5]}')
        return self

    def flash_state_dict(self, dtype=None):
        out = {}
        for k, v in self.state_dict().items():
            v = v.detach().cpu(); out[k] = (v.to(dtype) if dtype is not None and v.is_floating_point() else v).contiguous().clone()
        for lang, p in self.prompts.items(): out[f'prompt.{lang}'] = p.detach().cpu().float().contiguous().clone()
        return out


def load_config(folder):
    meta = json.loads((Path(folder) / 'config.json').read_text(encoding='utf-8'))
    return FlashConfig.from_dict(meta['model']), meta
