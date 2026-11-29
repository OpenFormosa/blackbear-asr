"""Vendored copy of ``barbet.mlx.model`` from https://github.com/OpenFormosa/Barbet (Apache 2.0).

Kept in sync by hand; BlackBear only needs the model and cache, not generation helpers.
"""


from __future__ import annotations

import glob
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import mlx.core as mx

_DTYPES = {"float32": mx.float32, "bfloat16": mx.bfloat16, "float16": mx.float16}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class BarbetMLXConfig:
    """The subset of ``BarbetConfig`` the inference path needs."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    global_attention_layers: List[int]
    mamba_layers: List[int]
    sliding_window_size: Optional[int] = None
    rms_norm_eps: float = 1.0e-6
    rope_theta: float = 10000.0
    rope_scaling: Optional[Dict[str, Any]] = None
    qk_norm: bool = True
    qk_logit_clip: bool = False
    qk_clip_threshold: float = 100.0
    attention_sink: bool = False
    mamba_d_state: int = 64
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    tie_word_embeddings: bool = True
    bos_token_id: Optional[int] = None
    eos_token_id: Optional[Union[int, List[int]]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BarbetMLXConfig":
        names = set(cls.__dataclass_fields__) - {"extra"}
        kw = {k: d[k] for k in names if k in d}
        # Same normalization as BarbetConfig._normalize_rope_scaling: transformers 5
        # writes the scaling dict as ``rope_parameters`` with ``rope_type``.
        scaling = d.get("rope_scaling") if d.get("rope_scaling") is not None else d.get("rope_parameters")
        if scaling:
            scaling = dict(scaling)
            rope_type = scaling.pop("rope_type", None)
            if "type" not in scaling and rope_type is not None:
                scaling["type"] = rope_type
            scaling.setdefault("type", "linear")
            if str(scaling["type"]).lower() in {"default", "none"}:
                scaling = None
        kw["rope_scaling"] = scaling or None
        kw["extra"] = {k: v for k, v in d.items() if k not in names}
        return cls(**kw)

    def layer_type(self, i: int) -> str:
        if i in self.global_attention_layers:
            return "global_attention"
        if i in self.mamba_layers:
            return "mamba"
        return "sliding_attention"


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
@dataclass
class QuantizedWeight:
    """Packed grouped-affine weight for ``mx.quantized_matmul``."""

    w: mx.array
    scales: mx.array
    biases: mx.array
    group_size: int
    bits: int


Weight = Union[mx.array, QuantizedWeight]


def linear(x: mx.array, w: Weight) -> mx.array:
    if isinstance(w, QuantizedWeight):
        return mx.quantized_matmul(x, w.w, w.scales, w.biases, transpose=True, group_size=w.group_size, bits=w.bits)
    return x @ w.T


def rms_norm(x: mx.array, w: mx.array, eps: float) -> mx.array:
    # Same order as BarbetRMSNorm: normalize in float32, cast, then scale.
    xf = x.astype(mx.float32)
    xf = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return xf.astype(w.dtype) * w


def rotate_half(x: mx.array) -> mx.array:
    x1, x2 = mx.split(x, 2, axis=-1)
    return mx.concatenate([-x2, x1], axis=-1)


def silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def softplus(x: mx.array) -> mx.array:
    return mx.logaddexp(x, mx.zeros_like(x))


# --------------------------------------------------------------------------- #
# RoPE (mirrors BarbetRotaryEmbedding)
# --------------------------------------------------------------------------- #
class Rope:
    def __init__(self, cfg: BarbetMLXConfig, is_global: bool) -> None:
        self.dim = cfg.head_dim
        self.base = float(cfg.rope_theta)
        self.type = "none"
        self.scale = None
        self.original = None
        rs = cfg.rope_scaling
        inv = 1.0 / (self.base ** (mx.arange(0, self.dim, 2, dtype=mx.float32) / self.dim))
        self.inv_native = inv
        self.inv_scaled = None
        if rs:
            t = str(rs.get("type", "linear")).lower()
            if str(rs.get("attention_scope", "all_attention")) == "global_only" and not is_global:
                t = "none"
            self.type = t
            factor = rs.get("factor")
            if t in {"linear", "llama3"} and factor:
                self.scale = float(factor)
            if t in {"llama3", "longrope2"}:
                self.original = int(rs.get("original_max_position_embeddings", rs.get("original_context_length")))
            if t == "llama3":
                lo, hi = float(rs["low_freq_factor"]), float(rs["high_freq_factor"])
                wavelength = (2.0 * math.pi) / inv
                scaled = mx.where(wavelength > self.original / lo, inv / self.scale, inv)
                smooth = (self.original / wavelength - lo) / (hi - lo)
                smoothed = (1.0 - smooth) * scaled / self.scale + smooth * scaled
                medium = (wavelength >= self.original / hi) & (wavelength <= self.original / lo)
                self.inv_scaled = mx.where(medium, smoothed, scaled)
            elif t == "longrope2":
                vec = [float(v) for v in rs["scale_vector"]]
                digest = hashlib.sha256(json.dumps(vec, separators=(",", ":")).encode()).hexdigest()
                expected = str(rs.get("scale_vector_sha256", digest))
                if expected != digest:
                    # Megatron hashes a float32 buffer; accept either convention.
                    import numpy as np

                    alt = hashlib.sha256(np.asarray(vec, dtype=np.float32).tobytes()).hexdigest()
                    if expected != alt:
                        raise ValueError("rope_scaling.scale_vector does not match scale_vector_sha256")
                if len(vec) != inv.shape[0]:
                    raise ValueError("rope_scaling.scale_vector must have head_dim / 2 entries")
                self.inv_scaled = inv / mx.array(vec, dtype=mx.float32)
            elif t not in {"none", "linear"}:
                raise ValueError(f"unsupported rope_scaling.type {t!r}")

    def __call__(self, positions: mx.array, scaled_branch: bool) -> Tuple[mx.array, mx.array]:
        p = positions.astype(mx.float32)
        if self.type == "linear" and self.scale and self.scale > 1.0:
            p = p / self.scale
        inv = self.inv_scaled if (scaled_branch and self.inv_scaled is not None) else self.inv_native
        freqs = p[:, None] * inv[None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        return mx.cos(emb), mx.sin(emb)


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
class KVCache:
    """Growing (global) or bounded (sliding-window) key/value buffer, batch 1+."""

    step = 256

    def __init__(self, window: Optional[int]) -> None:
        self.window = window
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.length = 0  # valid entries in the buffer
        self.first = 0   # absolute position of buffer[0]

    def update(self, k: mx.array, v: mx.array) -> Tuple[mx.array, mx.array]:
        n = k.shape[2]
        if self.keys is None or self.length + n > self.keys.shape[2]:
            grow = ((n + self.step - 1) // self.step) * self.step
            b, h, _, d = k.shape
            nk = mx.zeros((b, h, self.length + grow, d), dtype=k.dtype)
            nv = mx.zeros((b, h, self.length + grow, d), dtype=v.dtype)
            if self.keys is not None and self.length:
                nk[:, :, : self.length] = self.keys[:, :, : self.length]
                nv[:, :, : self.length] = self.values[:, :, : self.length]
            self.keys, self.values = nk, nv
        self.keys[:, :, self.length : self.length + n] = k
        self.values[:, :, self.length : self.length + n] = v
        self.length += n
        keys, values = self.keys[:, :, : self.length], self.values[:, :, : self.length]
        if self.window and self.length > self.window + self.step:
            # Drop keys no future query can see (keep window - 1 + headroom).
            drop = self.length - self.window
            self.keys = self.keys[:, :, drop : self.length]
            self.values = self.values[:, :, drop : self.length]
            self.first += drop
            self.length -= drop
        return keys, values


class BarbetMLXCache:
    def __init__(self, model: "BarbetMLX") -> None:
        cfg = model.config
        self.offset = 0
        self.scaled_branch: Optional[bool] = None
        self.kv: Dict[int, KVCache] = {}
        self.conv: Dict[int, Optional[mx.array]] = {}
        self.ssm: Dict[int, Optional[mx.array]] = {}
        for i, t in enumerate(model.layer_types):
            if t == "mamba":
                self.conv[i] = None
                self.ssm[i] = None
            else:
                self.kv[i] = KVCache(cfg.sliding_window_size if t == "sliding_attention" else None)

    def state(self) -> List[mx.array]:
        out = []
        for c in self.kv.values():
            if c.keys is not None:
                out += [c.keys, c.values]
        out += [v for v in self.conv.values() if v is not None]
        out += [v for v in self.ssm.values() if v is not None]
        return out


# --------------------------------------------------------------------------- #
# Mamba2 selective scan
# --------------------------------------------------------------------------- #
def _segsum(x: mx.array) -> mx.array:
    """x [..., T] -> [..., T, T] with out[i, j] = sum(x[j+1 .. i]) for i >= j, else -inf."""
    t = x.shape[-1]
    cs = mx.cumsum(x, axis=-1)
    out = cs[..., :, None] - cs[..., None, :]
    mask = mx.tril(mx.ones((t, t), dtype=mx.bool_))
    return mx.where(mask, out, -mx.inf)


def ssd_scan(
    x: mx.array, dt: mx.array, a: mx.array, b: mx.array, c: mx.array, state: Optional[mx.array], chunk: int = 64
) -> Tuple[mx.array, mx.array]:
    """Chunked Mamba2 scan (state-space duality), float32.

    x [B, L, H, P]; dt [B, L, H] (already softplus-ed); a [H] (negative);
    b, c [B, L, H, N] (already expanded from groups to heads);
    state [B, H, P, N] or None. Returns y [B, L, H, P] (without the D skip)
    and the final state. Exactly the recurrence of ``_selective_scan``,
    evaluated chunk-parallel instead of token by token.
    """
    bsz, length, h, p = x.shape
    n = b.shape[-1]
    pad = (-length) % chunk
    if pad:
        zpad = lambda t: mx.pad(t, [(0, 0), (0, pad)] + [(0, 0)] * (t.ndim - 2))
        x, dt, b, c = zpad(x), zpad(dt), zpad(b), zpad(c)  # dt = 0 -> no decay, no input
    nc = x.shape[1] // chunk
    xd = (x * dt[..., None]).reshape(bsz, nc, chunk, h, p)
    ad = (dt * a[None, None, :]).reshape(bsz, nc, chunk, h).transpose(0, 3, 1, 2)  # [B, H, C, T]
    b = b.reshape(bsz, nc, chunk, h, n)
    c = c.reshape(bsz, nc, chunk, h, n)
    a_cum = mx.cumsum(ad, axis=-1)  # [B, H, C, T]

    # 1. within-chunk output
    lmat = mx.exp(_segsum(ad))  # [B, H, C, T, T]
    y_diag = mx.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", c, b, lmat, xd)
    # 2. state contributed by each chunk
    decay = mx.exp(a_cum[..., -1:] - a_cum)  # [B, H, C, T]
    states = mx.einsum("bclhn,bhcl,bclhp->bchpn", b, decay, xd)
    # 3. carry states across chunks
    if state is None:
        state = mx.zeros((bsz, h, p, n), dtype=mx.float32)
    states = mx.concatenate([state[:, None], states], axis=1)  # [B, C+1, H, P, N]
    chunk_decay = mx.exp(_segsum(mx.pad(a_cum[..., -1], [(0, 0), (0, 0), (1, 0)])))  # [B, H, C+1, C+1]
    new_states = mx.einsum("bhzc,bchpn->bzhpn", chunk_decay, states)
    states, final = new_states[:, :-1], new_states[:, -1]
    # 4. output from the carried state
    y_off = mx.einsum("bclhn,bchpn,bhcl->bclhp", c, states, mx.exp(a_cum))
    y = (y_diag + y_off).reshape(bsz, nc * chunk, h, p)[:, :length]
    return y, final


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class BarbetMLX:
    """Barbet causal LM for inference.

    ``weights`` maps the Hugging Face parameter names, without the ``model.``
    prefix (``layers.3.mixer.A_log``, ``embed_tokens.weight``, ...), plus an
    optional ``lm_head.weight`` for untied checkpoints.
    """

    def __init__(self, config: BarbetMLXConfig, weights: Dict[str, mx.array], dtype: str = "float32") -> None:
        self.config = cfg = config
        self.dtype = _DTYPES[dtype]
        self.layer_types = [cfg.layer_type(i) for i in range(cfg.num_hidden_layers)]
        self.nh, self.nkv, self.hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.inner = cfg.hidden_size * cfg.mamba_expand
        self.d_state = max(cfg.mamba_d_state, 1)
        self.d_conv = cfg.mamba_d_conv
        self.m_heads = self.inner // self.hd
        self.m_groups = cfg.num_key_value_heads
        self.heads_per_group = self.m_heads // self.m_groups
        self.ropes = {
            True: Rope(cfg, is_global=True),
            False: Rope(cfg, is_global=False),
        }
        self.original_context = None
        rs = cfg.rope_scaling
        if isinstance(rs, dict) and str(rs.get("type", "")).lower() in {"llama3", "longrope2"}:
            self.original_context = int(rs.get("original_max_position_embeddings", rs.get("original_context_length")))

        keep_fp32 = ("A_log", "D", "dt_bias")
        w: Dict[str, Weight] = {}
        for k, v in weights.items():
            w[k] = v.astype(mx.float32) if k.endswith(keep_fp32) else v.astype(self.dtype)
        self.w = w
        self.embed = w["embed_tokens.weight"]
        self.head: Weight = w.get("lm_head.weight", self.embed) if not cfg.tie_word_embeddings else self.embed
        # Pre-fuse the per-layer pieces the decode step uses every token.
        self._mamba_fused: Dict[int, Dict[str, mx.array]] = {}
        for i, t in enumerate(self.layer_types):
            if t == "mamba":
                pre = f"layers.{i}.mixer."
                cw = mx.concatenate([w[pre + "conv_x.weight"], w[pre + "conv_b.weight"], w[pre + "conv_c.weight"]], axis=0)
                cb = mx.concatenate([w[pre + "conv_x.bias"], w[pre + "conv_b.bias"], w[pre + "conv_c.bias"]], axis=0)
                self._mamba_fused[i] = {
                    "conv_w": cw[:, 0, :].astype(mx.float32),  # [C, K]
                    "conv_b": cb.astype(mx.float32),
                    "a": -mx.exp(w[pre + "A_log"]),
                }
        self.quantized_bits: Optional[int] = None

    # ------------------------------------------------------------------ build
    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: str,
        dtype: str = "float32",
        quantize: Optional[int] = None,
        group_size: int = 64,
        revision: Optional[str] = None,
    ) -> "BarbetMLX":
        """Load from a local folder or a Hugging Face repo id.

        ``dtype``: ``float32`` (default, matches the torch reference),
        ``bfloat16`` or ``float16`` for weights and activations.
        ``quantize``: 8 or 4 to quantize every linear layer and the LM head.
        """
        path = path_or_repo
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download

            path = snapshot_download(path_or_repo, revision=revision, allow_patterns=["*.json", "*.safetensors"])
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            cfg = BarbetMLXConfig.from_dict(json.load(f))
        weights: Dict[str, mx.array] = {}
        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {path}")
        for fn in files:
            for k, v in mx.load(fn).items():
                if k.startswith("model."):
                    k = k[len("model."):]
                elif not k.startswith("lm_head."):
                    continue  # MTP heads and other extras are not used for inference
                weights[k] = v
        model = cls(cfg, weights, dtype=dtype)
        if quantize:
            model.quantize(bits=quantize, group_size=group_size)
        mx.eval(model.parameters())
        return model

    def parameters(self) -> List[mx.array]:
        out: List[mx.array] = []
        for v in list(self.w.values()) + [self.head]:
            out += [v.w, v.scales, v.biases] if isinstance(v, QuantizedWeight) else [v]
        return out

    def quantize(self, bits: int = 8, group_size: int = 64) -> int:
        """Quantize all projection weights and the LM head in place. Returns the count."""
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        n = 0
        for k, v in list(self.w.items()):
            if isinstance(v, mx.array) and v.ndim == 2 and k.endswith("proj.weight") and v.shape[1] % group_size == 0:
                self.w[k] = QuantizedWeight(*mx.quantize(v, group_size=group_size, bits=bits), group_size, bits)
                n += 1
        if isinstance(self.head, mx.array) and self.head.shape[1] % group_size == 0:
            # The input embedding stays a dense table (a gather reads a few rows);
            # only the output projection, which reads the whole table each token, is packed.
            self.head = QuantizedWeight(*mx.quantize(self.head, group_size=group_size, bits=bits), group_size, bits)
            n += 1
        self.quantized_bits = bits
        return n

    def make_cache(self) -> BarbetMLXCache:
        return BarbetMLXCache(self)

    # ------------------------------------------------------------------ pieces
    def embed_tokens(self, ids: mx.array) -> mx.array:
        return self.embed[ids]

    def logits(self, hidden: mx.array) -> mx.array:
        return linear(hidden, self.head).astype(mx.float32)

    def _attention(self, i: int, x: mx.array, cache: Optional[BarbetMLXCache], offset: int, scaled: bool) -> mx.array:
        cfg = self.config
        pre = f"layers.{i}.mixer."
        bsz, s, _ = x.shape
        q = linear(x, self.w[pre + "q_proj.weight"]).reshape(bsz, s, self.nh, self.hd).transpose(0, 2, 1, 3)
        k = linear(x, self.w[pre + "k_proj.weight"]).reshape(bsz, s, self.nkv, self.hd).transpose(0, 2, 1, 3)
        v = linear(x, self.w[pre + "v_proj.weight"]).reshape(bsz, s, self.nkv, self.hd).transpose(0, 2, 1, 3)
        if cfg.qk_norm:
            q = rms_norm(q, self.w[pre + "q_norm.weight"], cfg.rms_norm_eps)
            k = rms_norm(k, self.w[pre + "k_norm.weight"], cfg.rms_norm_eps)
        sliding = self.layer_types[i] == "sliding_attention"
        cos, sin = self.ropes[not sliding](mx.arange(offset, offset + s), scaled)
        cos, sin = cos.astype(q.dtype), sin.astype(q.dtype)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin

        first = offset
        if cache is not None:
            kv = cache.kv[i]
            first = kv.first
            k, v = kv.update(k, v)
        kv_len = k.shape[2]
        window = cfg.sliding_window_size if sliding else None
        qpos = mx.arange(offset, offset + s)[:, None]
        kpos = mx.arange(first, first + kv_len)[None, :]
        need_mask = s > 1 or (window is not None and window > 0 and kv_len > window)
        allowed = None
        if need_mask:
            allowed = kpos <= qpos
            if window is not None and window > 0:
                allowed = allowed & (kpos >= qpos - window + 1)

        scale = 1.0 / math.sqrt(self.hd)
        if not cfg.qk_logit_clip and not cfg.attention_sink:
            mask = None
            if allowed is not None:
                mask = mx.where(allowed, mx.array(0.0, dtype=q.dtype), mx.array(-mx.inf, dtype=q.dtype))
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        else:
            groups = self.nh // self.nkv
            kk = mx.repeat(k, groups, axis=1)
            vv = mx.repeat(v, groups, axis=1)
            sc = (q @ kk.transpose(0, 1, 3, 2)).astype(mx.float32) * scale
            if cfg.qk_logit_clip:
                thr = float(cfg.qk_clip_threshold)
                sc = thr * mx.tanh(sc / thr)
            if allowed is not None:
                sc = mx.where(allowed[None, None], sc, -mx.inf)
            if cfg.attention_sink:
                sink = self.w[pre + "sink_logits"].astype(mx.float32).reshape(1, self.nh, 1, 1)
                m = mx.maximum(mx.max(sc, axis=-1, keepdims=True), sink)
                e = mx.exp(sc - m)
                probs = e / (mx.sum(e, axis=-1, keepdims=True) + mx.exp(sink - m))
            else:
                probs = mx.softmax(sc, axis=-1)
            out = probs.astype(vv.dtype) @ vv
        out = out.transpose(0, 2, 1, 3).reshape(bsz, s, self.nh * self.hd)
        return linear(out, self.w[pre + "o_proj.weight"])

    def _mamba(self, i: int, x: mx.array, cache: Optional[BarbetMLXCache]) -> mx.array:
        pre = f"layers.{i}.mixer."
        fz = self._mamba_fused[i]
        bsz, s, _ = x.shape
        z = linear(x, self.w[pre + "in_proj_z.weight"])
        xx = linear(x, self.w[pre + "in_proj_x.weight"])
        bb = linear(x, self.w[pre + "in_proj_b.weight"])
        cc = linear(x, self.w[pre + "in_proj_c.weight"])
        dt = linear(x, self.w[pre + "in_proj_dt.weight"]).astype(mx.float32)
        raw = mx.concatenate([xx, bb, cc], axis=-1).astype(mx.float32)  # [B, S, C]
        k = self.d_conv
        prev = cache.conv[i] if cache is not None else None  # [B, C, K] latest raw inputs
        if prev is None:
            hist = mx.zeros((bsz, k - 1, raw.shape[-1]), dtype=mx.float32)
        else:
            hist = prev[:, :, 1:].transpose(0, 2, 1)
        full = mx.concatenate([hist, raw], axis=1)  # [B, K-1+S, C]
        conv = fz["conv_b"]
        for t in range(k):
            conv = conv + full[:, t : t + s, :] * fz["conv_w"][:, t]
        conv = silu(conv)
        if cache is not None:
            cache.conv[i] = full[:, -k:, :].transpose(0, 2, 1)
        xs, bs, cs = mx.split(conv, [self.inner, self.inner + self.m_groups * self.d_state], axis=-1)
        xs = xs.reshape(bsz, s, self.m_heads, self.hd)
        bs = mx.repeat(bs.reshape(bsz, s, self.m_groups, self.d_state), self.heads_per_group, axis=2)
        cs = mx.repeat(cs.reshape(bsz, s, self.m_groups, self.d_state), self.heads_per_group, axis=2)
        dt = softplus(dt + self.w[pre + "dt_bias"])
        a = fz["a"]
        state = cache.ssm[i] if cache is not None else None
        if s == 1:
            if state is None:
                state = mx.zeros((bsz, self.m_heads, self.hd, self.d_state), dtype=mx.float32)
            da = mx.exp(dt[:, 0] * a)  # [B, H]
            state = state * da[:, :, None, None] + (dt[:, 0, :, None, None] * xs[:, 0, :, :, None]) * bs[:, 0, :, None, :]
            y = mx.sum(state * cs[:, 0, :, None, :], axis=-1)[:, None]  # [B, 1, H, P]
        else:
            y, state = ssd_scan(xs, dt, a, bs, cs, state)
        if cache is not None:
            cache.ssm[i] = state
        y = y + self.w[pre + "D"][None, None, :, None] * xs
        y = y.reshape(bsz, s, self.inner)
        # gated grouped RMSNorm (eps 1e-5, norm after gate)
        g = y * silu(z.astype(mx.float32))
        g = g.reshape(bsz, s, self.m_groups, self.inner // self.m_groups)
        g = g * mx.rsqrt(mx.mean(g * g, axis=-1, keepdims=True) + 1.0e-5)
        nw = self.w[pre + "norm.weight"]
        g = g.astype(nw.dtype).reshape(bsz, s, self.inner) * nw
        return linear(g.astype(self.dtype), self.w[pre + "out_proj.weight"])

    def _mlp(self, i: int, x: mx.array) -> mx.array:
        pre = f"layers.{i}.mlp."
        return linear(silu(linear(x, self.w[pre + "gate_proj.weight"])) * linear(x, self.w[pre + "up_proj.weight"]),
                      self.w[pre + "down_proj.weight"])

    # ------------------------------------------------------------------ forward
    def __call__(self, inputs_embeds: mx.array, cache: Optional[BarbetMLXCache] = None) -> mx.array:
        """``inputs_embeds`` [B, S, H] -> final hidden states [B, S, H] (after the last norm).

        With a cache, positions continue from ``cache.offset`` and the cache is
        updated, so calling this on a prompt and then on one token at a time is
        incremental decoding. Prompts can be fed in several chunks.
        """
        cfg = self.config
        h = inputs_embeds.astype(self.dtype)
        s = h.shape[1]
        offset = cache.offset if cache is not None else 0
        scaled = False
        if self.original_context is not None:
            if cache is not None:
                if cache.scaled_branch is None:
                    cache.scaled_branch = offset + s > self.original_context
                elif not cache.scaled_branch and offset + s > self.original_context:
                    raise ValueError("cache crossed the original RoPE context; re-run the prompt without a cache")
                scaled = cache.scaled_branch
            else:
                scaled = offset + s > self.original_context
        for i, t in enumerate(self.layer_types):
            normed = rms_norm(h, self.w[f"layers.{i}.input_layernorm.weight"], cfg.rms_norm_eps)
            if t == "mamba":
                mixed = self._mamba(i, normed, cache)
            else:
                mixed = self._attention(i, normed, cache, offset, scaled)
            h = h + mixed.astype(h.dtype)
            h = h + self._mlp(i, rms_norm(h, self.w[f"layers.{i}.post_attention_layernorm.weight"], cfg.rms_norm_eps))
        if cache is not None:
            cache.offset += s
        return rms_norm(h, self.w["norm.weight"], cfg.rms_norm_eps)

    def prefill(self, inputs_embeds: mx.array, cache: BarbetMLXCache, chunk_size: int = 512) -> mx.array:
        """Run a long prompt through the cache in chunks; returns the last position's hidden state."""
        last = None
        for start in range(0, inputs_embeds.shape[1], chunk_size):
            last = self(inputs_embeds[:, start : start + chunk_size], cache)[:, -1]
            mx.eval(last, cache.state())
        return last
