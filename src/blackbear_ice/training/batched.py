"""Batched GPU training forward for the ICE encoder.

The reference modules (frontend.py, blocks.py, encoder.py) process one recording, chunk by chunk, with per-frame Python
bookkeeping: correct and streaming-exact, but far too slow to train the formal 640-wide model.  This file computes the
same function for a padded batch with the SAME parameters (no new weights, identical state_dict):

* resampler: the windowed-sinc interpolation is a fixed polyphase filter for a rational rate ratio -> one strided conv;
* log-Mel: unfold + rFFT, per-frame normalisation, one zero-padded final frame (the reference EOF frame);
* chunk-causal attention: the streaming rule "queries of chunk c see keys of chunks <= c inside the left window" is an
  attention mask; chunk membership and the 24 kHz time coordinates are closed-form integers per frame;
* causal convolutions: left zero padding, right padding of a batch cannot reach valid frames.

tests/test_batched_equivalence.py checks all outputs against the reference streaming path.  Only the registered
zero-lookahead offline_streaming_policy with lm_audio_rate 12.5 is implemented.
"""
import math
import warnings
from dataclasses import dataclass
import torch
from torch.nn import functional as F

BIG = 1 << 40
RADIUS = 16  # StatefulResampler default


@dataclass
class FramePlan:
    n_out: torch.Tensor      # [B] samples on the 24 kHz grid
    n_frames: torch.Tensor   # [B] 100 Hz log-Mel frames (last one is the zero-padded EOF frame)
    rep_end: torch.Tensor    # [B,F] end of the represented interval (24 kHz samples); BIG on padding
    chunk: torch.Tensor      # [B,F] index of the streaming chunk that emits the frame; BIG on padding

    def stage(self, stride):
        n = self.n_frames
        for _ in range(int(math.log2(stride))): n = (n + 1) // 2
        return n, self.rep_end[:, ::stride], self.chunk[:, ::stride]


def frame_plan(n_src, source_rate, cfg):
    """Integer bookkeeping of frontend.StatefulAcousticFrontend.push(final=True) + model.encode_preprocessed."""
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
    g = math.gcd(source_rate, target_rate); p, q = source_rate // g, target_rate // g  # output i=q*m+r reads source p*m+c_r+off
    cutoff = 0.95 * min(1., target_rate / source_rate)
    off = torch.arange(-RADIUS + 1, RADIUS + 1, dtype=torch.float64)
    shifts = [(r * p) // q for r in range(q)]
    kernel = torch.zeros(q, RADIUS * 2 + max(shifts), dtype=torch.float64)
    for r in range(q):
        # same double-precision expression as the reference: pos = i*src/dst, distance = pos - idx
        pos = torch.tensor(float(r) * source_rate / target_rate, dtype=torch.float64)
        d = (pos - torch.floor(pos)) - off
        w = cutoff * torch.sinc(d * cutoff) * (.5 + .5 * torch.cos(math.pi * d / RADIUS)); w = w * (d.abs() < RADIUS); w = w / w.sum()
        kernel[r, shifts[r]:shifts[r] + 2 * RADIUS] = w
    return kernel.float().to(device)[:, None], p, q


class BatchedFrontend:
    """wave [B,N] float32 in [-1,1] (zero padded), n_src [B] -> log-Mel [B,F,n_mels] + FramePlan."""
    def __init__(self, frontend):
        self.cfg = frontend.config; self.frontend = frontend; self._kernels = {}  # buffers are read at call time (they move with .to())

    def resample(self, wave, source_rate, n_out):
        dst = self.cfg.sample_rate
        if source_rate == dst: return wave
        key = (source_rate, wave.device)
        if key not in self._kernels: self._kernels[key] = polyphase_kernel(source_rate, dst, wave.device)
        kernel, p, q = self._kernels[key]
        m = -(-int(n_out.max()) // q); need = p * (m - 1) + kernel.shape[-1]
        x = F.pad(wave, (RADIUS - 1, max(0, need - wave.shape[1] - (RADIUS - 1))))
        y = F.conv1d(x[:, None], kernel, stride=p)[:, :, :m]          # [B,q,m]
        return y.transpose(1, 2).reshape(wave.shape[0], -1)

    @torch.no_grad()
    def __call__(self, wave, n_src, source_rate):
        cfg = self.cfg; win, hop = cfg.win_length, cfg.hop_length
        with torch.autocast(device_type=wave.device.type, enabled=False):
            wave = wave.float()
            wave = wave * (torch.arange(wave.shape[1], device=wave.device)[None] < n_src[:, None])
            plan = frame_plan(n_src, source_rate, cfg)
            y = self.resample(wave, source_rate, plan.n_out)
            total = (int(plan.n_frames.max()) - 1) * hop + win
            y = F.pad(y, (0, max(0, total - y.shape[1])))[:, :total]
            y = y * (torch.arange(total, device=y.device)[None] < plan.n_out[:, None])
            frames = y.unfold(1, win, hop)
            with warnings.catch_warnings():
                # On Apple MPS, rfft resizes an internal output tensor and PyTorch
                # emits a deprecation UserWarning. The result is correct (same
                # transcripts as CPU), so silence only that message (issue #1).
                warnings.filterwarnings("ignore", message="An output with one or more elements was resized")
                power = torch.fft.rfft(frames * self.frontend.window.float(), n=win).abs().square()
            mel = (power @ self.frontend.mel_filters.float()).clamp_min(1e-10).log()
            mel = (mel - mel.mean(-1, keepdim=True)) / mel.std(-1, keepdim=True, unbiased=False).clamp_min(1e-5)
            mel = mel * (plan.rep_end < BIG)[:, :, None]
        return mel, plan


def causal_conv(conv, x, stride=1):
    """blocks.CausalConv over a whole padded batch: x [B,L,C] -> [B,ceil(L/stride),C']."""
    k = conv.conv.kernel_size[0]
    return F.conv1d(F.pad(x.transpose(1, 2), (k - 1, 0)), conv.conv.weight, conv.conv.bias, stride=stride, groups=conv.conv.groups).transpose(1, 2)


def attention_geometry(rep_end, chunk, window):
    """allowed [B,1,L,L] and time distance in seconds [B,1,L,L] of blocks.ICEBlock.step for one stage."""
    q_t, k_t = rep_end[:, :, None], rep_end[:, None, :]
    allowed = (chunk[:, None, :] <= chunk[:, :, None]) & (k_t >= q_t - window)
    delta = torch.where(allowed, (q_t - k_t).abs(), torch.zeros_like(q_t)).float() / 24000
    return allowed[:, None], delta[:, None]


def block_forward(block, x, ins, ins_mask, allowed, delta):
    """blocks.ICEBlock.step for a batch.  ins [B,T,c] instruction tokens, ins_mask [B,T] True = real token."""
    x = x + .5 * block.ff1(block.norms[0](x)); n = block.norms[1](x)
    q, k, v = block.qkv(n).chunk(3, -1)
    condition = None
    if block.mode in ('query_gated', 'text_kv_cross_attention'):
        tq = block.read_query(n); tk = block.read_key(ins); tv = block.read_value(ins)
        w = (tq @ tk.transpose(-1, -2) / math.sqrt(tq.shape[-1])).masked_fill(~ins_mask[:, None], float('-inf')).softmax(-1)
        condition = w @ tv
        if block.mode == 'query_gated': q = q * (1 + .1 * block.gamma(condition).tanh()) + .1 * block.beta(condition).tanh()
    B, L, _ = x.shape
    def heads(t): return t.view(B, L, block.heads, block.hd).transpose(1, 2)
    bias = (-F.softplus(block.relative_slope.float())[None, :, None, None] * delta).masked_fill(~allowed, float('-inf'))
    attended = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), attn_mask=bias.to(q.dtype))
    branch = block.out(attended.transpose(1, 2).reshape(B, L, -1))
    if condition is not None and block.mode == 'query_gated': branch = branch * (1 + .1 * block.gate(condition).tanh())
    if condition is not None and block.mode == 'text_kv_cross_attention': branch = branch + block.text_residual(condition)
    x = x + block.drop(branch)
    conv = causal_conv(block.depthwise, F.glu(block.point_in(block.norms[2](x)), dim=-1))
    x = x + block.drop(block.point_out(F.silu(conv)))
    x = x + .5 * block.ff2(block.norms[3](x))
    return block.norms[4](x)


def encoder_forward(encoder, mel, plan, ins, ins_mask, checkpoint=False):
    """encoder.ICEEncoder._process over all chunks at once.  Returns features at 50 / 25 / 12.5 Hz and the neutral anchor."""
    cfg = encoder.config
    if cfg.lm_audio_rate != 12.5: raise NotImplementedError('batched path implements the 12.5 Hz audio rate only')
    f = causal_conv(encoder.input_conv, mel.to(encoder.input_conv.conv.weight.dtype), stride=2)
    a = f
    for layer, norm in zip(encoder.anchor.layers, encoder.anchor.norms): a = norm(a + F.silu(causal_conv(layer, a)))
    if cfg.conditioning == 'adapter_only':
        mean = (ins * ins_mask[:, :, None]).sum(1) / ins_mask.sum(1, keepdim=True)
        f = f + .1 * encoder.adapter(mean)[:, None].tanh()
    out = {'anchor': a}; lengths = {}
    for i, stage in enumerate(encoder.stages):
        if i: f = causal_conv(encoder.down[i - 1], f, stride=2)
        n, rep, chunk = plan.stage(2 << i)
        allowed, delta = attention_geometry(rep, chunk, stage[0].window)
        for block in stage:
            if checkpoint and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint as ckpt
                f = ckpt(block_forward, block, f, ins, ins_mask, allowed, delta, use_reentrant=False)
            else: f = block_forward(block, f, ins, ins_mask, allowed, delta)
        out[('h50', 'h25', 'h12')[i]] = f; lengths[('n50', 'n25', 'n12')[i]] = n
    return {**out, **lengths}
