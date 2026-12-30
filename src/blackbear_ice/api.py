"""BlackBear-ASR: public inference API.

    from blackbear_ice.api import BlackBearASR
    asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr")      # or a local folder made by scripts/export_release.py
    asr.transcribe("audio.wav")                                          # Taiwanese Mandarin, with punctuation
    asr.transcribe("audio.wav", language="nan")                          # Taiwanese Hokkien -> Mandarin-character subtitles
    asr.transcribe("audio.wav", hotwords=["台積電", "黃仁勳"])            # words that may occur
    asr.transcribe("audio.wav", draft="另一個辨識器的輸出")                # correct a draft against the audio
    asr.transcribe("lecture.wav")                                        # longer than 30 s: cut at pauses into <= 25 s windows
    asr.segments("lecture.wav")                                          # the same, with the time of every window
    asr.transcribe("audio.wav", joint=True)                              # slower and more accurate: Barbet and the CTC head decide together
    asr.transcribe("audio.wav", helper=Qwen3ASRHelper.from_pretrained())  # and a second recognizer where Barbet is unsure (joint.py)
    asr.ask("audio.wav", "這段音訊有沒有提到「老師」？")                    # free question about the recording
    for event in asr.stream("audio.wav"): print(event)                   # live captions, one event per 640 ms chunk

The release folder holds:
    config.json                 what this file needs to rebuild the model (no training metadata); the Hub counts
                                downloads by this file, so it must stay at the top level
    blackbear_asr.json          same content, kept for code released before config.json existed
    encoder_config.yaml         acoustic encoder (ICEConfig)
    acoustic.safetensors        encoder, conditioner, bridge and CTC heads
    aux.safetensors             auxiliary heads (prosody / speaker); not needed for text output, kept so that fine-tuning can resume them
    acoustic_tokenizer.json     CTC vocabulary of the acoustic heads (joint decoding, fine-tuning and diagnostics)
    barbet/                     the fine-tuned Barbet language model: code, config, tokenizer, model.safetensors
"""
from __future__ import annotations

import json
import subprocess
import unicodedata
import warnings
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np
import torch

# Instruction texts the model was trained with (src/blackbear_ice/training/tasks.py, first phrasing of each family).
LANGUAGE_TASK = {'zh': 'asr_zh', 'nan': 'asr_nan', 'auto': 'asr_auto', 'en': 'asr_en', 'ja': 'asr_ja', 'hak': 'asr_hak'}
TRANSCRIBE = {'asr_zh': '請將這段語音逐字轉寫成文字。', 'asr_nan': '請將這段臺語語音寫成文字。', 'asr_auto': '請將這段音訊中的語音或歌詞寫成文字。',
              'asr_en': '請將這段英語語音逐字轉寫成文字。', 'asr_ja': '請將這段日語語音逐字轉寫成文字。', 'asr_hak': '請將這段客語語音寫成文字。'}
NO_PUNCT = '不要加標點符號。'
JSON_OUT = '請以 JSON 格式輸出，欄位名稱為 transcript。'
HOTWORDS = '可能出現的詞：{}。'
CORRECT = '請依據音訊校正這份草稿：{}'
STREAM = '（即時字幕）請寫出到目前為止聽到的內容。'
NO_SPEECH = '（沒有語音）'
SAMPLE_RATE = 16000          # what the model is fed; other rates are resampled first
CHUNK_SECONDS = 0.64         # the encoder works in 640 ms chunks without look-ahead
SINGLE_PASS_SECONDS = 30.0   # the model was trained on windows of at most 30 s; longer input is cut first (see split_at_pauses)
WINDOW_SECONDS = 25.0        # target window length for long input: the length the documentation always recommended
WINDOW_PAD = 0.2             # seconds of audio added on both sides of a window, so a cut never clips a syllable
HOTWORD_LIST_MAX = 7         # training lists held 2-7 words (training/tasks.py: 1-3 true words + 1-4 distractors)
# Loudness normalization of the field notes (2026-12-08 lecture recording, phone on a desk, about -40 dB): the best of the
# preprocessing variants tried.  Adding afftdn denoising after it was slightly worse, Demucs vocal separation gave the most loops.
LOUDNORM_FILTER = 'highpass=f=70,dynaudnorm=f=250:g=15:p=0.9:m=20,alimiter=limit=0.95'


def load_audio(audio, sample_rate: int | None = None) -> np.ndarray:
    """path / int16 or float array -> int16 mono at 16 kHz"""
    if isinstance(audio, (str, Path)):
        import soundfile as sf
        audio, sample_rate = sf.read(str(audio), dtype='float32', always_2d=True)
        audio = audio.mean(1)
    else:
        if sample_rate is None: raise ValueError('sample_rate is required when audio is an array')
        audio = np.asarray(audio)
        if audio.ndim == 2: audio = audio.mean(1) if audio.shape[1] <= 8 else audio.mean(0)
        audio = audio.astype(np.float32) / 32768. if audio.dtype == np.int16 else audio.astype(np.float32)
    if sample_rate != SAMPLE_RATE:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sample_rate), SAMPLE_RATE); audio = resample_poly(audio, SAMPLE_RATE // g, int(sample_rate) // g).astype(np.float32)
    return (np.clip(audio, -1., 1.) * 32767.).astype(np.int16)


def normalize_loudness(wave: np.ndarray, ffmpeg: str = 'ffmpeg') -> np.ndarray:
    """int16 16 kHz -> the same audio after ffmpeg's dynamic loudness normalization (LOUDNORM_FILTER).  Opt-in: it helped a quiet,
    far-field lecture recording; on close-talk audio it is not needed, and no reported number used it.  Needs ffmpeg on the PATH."""
    cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-f', 's16le', '-ar', str(SAMPLE_RATE), '-ac', '1', '-i', 'pipe:0',
           '-af', LOUDNORM_FILTER, '-f', 's16le', '-ar', str(SAMPLE_RATE), '-ac', '1', 'pipe:1']
    try: out = subprocess.run(cmd, input=np.asarray(wave, dtype='<i2').tobytes(), capture_output=True, check=True).stdout
    except FileNotFoundError: raise RuntimeError('normalize=True needs ffmpeg (https://ffmpeg.org) on the PATH') from None
    return np.frombuffer(out, dtype='<i2').astype(np.int16)


def split_at_pauses(wave: np.ndarray, window: float = WINDOW_SECONDS, min_window: float = 10.0) -> list[tuple[int, int]]:
    """Cut a long int16 16 kHz recording into windows of at most `window` seconds, each ending at a pause.
    Inside the part of each window between `min_window` and `window` seconds, the cut goes to the middle of the quietest 300 ms
    (lowest RMS energy).  No threshold is needed: on any recording the gap between two words is quieter than the words.  Windows
    that hold only silence are left in: the model answers （沒有語音） for them, and transcribe() drops that answer.
    Returns (start, end) sample indices that cover the whole recording without overlap."""
    n = len(wave); size = int(window * SAMPLE_RATE)
    if n <= size: return [(0, n)]
    hop = SAMPLE_RATE // 100                                     # 10 ms frames
    x = wave[:n // hop * hop].astype(np.float32).reshape(-1, hop)
    energy = np.convolve((x * x).mean(1), np.ones(30) / 30, mode='same')     # 300 ms moving average
    out = []; start = 0
    while n - start > size:
        lo, hi = (start + int(min_window * SAMPLE_RATE)) // hop, (start + size) // hop
        cut = (lo + int(np.argmin(energy[lo:hi]))) * hop if hi > lo else start + size
        out.append((start, cut)); start = cut
    out.append((start, n))
    return out


def _check_hotwords(words: list[str]) -> None:
    """Warnings from the field notes: the model writes what the list suggests, even when the recording says something else."""
    if any(any(c.isdigit() for c in unicodedata.normalize('NFKC', w)) or any(c in '〇零一二三四五六七八九十百千萬' for c in w) and
           any(c in '度歲年月日號點秒' for c in w) for w in words):
        warnings.warn('hotwords contain a number: the model tends to write the number from the list instead of the one spoken. '
                      'Keep numbers out of hotwords, and check every number against a run without hotwords.', stacklevel=3)
    if len(words) > HOTWORD_LIST_MAX:
        warnings.warn(f'{len(words)} hotwords: training used lists of at most {HOTWORD_LIST_MAX}. Longer lists insert more listed '
                      'words that were not spoken; give each window only the words of its own topic.', stacklevel=3)


def _mostly_latin(text: str) -> bool:
    """True when a partial has letters but not a single Han character (a code-switched sentence always keeps some)"""
    return any(c.isalpha() for c in text) and not any('\u3400' <= c <= '\u9fff' or '\uf900' <= c <= '\ufaff' for c in text)


def _content(text: str) -> list[tuple[str, int]]:
    """(normalized character, index in text) for every character that is not punctuation or space.  NFKC folds full / half width,
    and Latin letters are lower-cased, so '，' vs '.' or 'ＡＩ' vs 'ai' do not count as a disagreement."""
    out = []
    for i, ch in enumerate(text):
        if ch.isspace() or unicodedata.category(ch)[0] in 'PZ': continue
        for c in unicodedata.normalize('NFKC', ch).lower():
            if not (c.isspace() or unicodedata.category(c)[0] in 'PZ'): out.append((c, i))
    return out


def _extend_committed(committed: str, prev: str, part: str) -> str:
    """Local agreement that ignores punctuation, spacing and width (#23).  The two partials agree on their first k content characters;
    committed grows to cover them, appending part's own text (punctuation included) after what is already committed.  Committed text is
    never rewritten: if its content no longer matches the start of part (a word changed), nothing is added."""
    a, b = _content(prev), _content(part)
    k = 0
    while k < min(len(a), len(b)) and a[k][0] == b[k][0]: k += 1
    c = _content(committed)
    if k <= len(c) or [x for x, _ in c] != [x for x, _ in b[:len(c)]]: return committed
    start = b[len(c) - 1][1] + 1 if c else 0      # part's own punctuation after the committed text is kept ...
    if committed and not _content(committed[-1]):   # ... unless committed already ends with punctuation
        while start < len(part) and not _content(part[start]): start += 1
    return committed + part[start:b[k - 1][1] + 1]


def _join_answer(answer: str, generated: str) -> str:
    """forced start + generated rest; with no forced start this is the plain decoded text, stripped as before"""
    return (answer + generated).strip() if answer else generated.strip()


def _forced_start(committed: str) -> str:
    """The part of the committed text a partial is forced to start with: up to its last punctuation mark.  Forcing text that ends
    inside a word splits it into tokens the model never writes (「圖」 + 「書館」 instead of 「圖書館」), and the model then skips or
    garbles the rest of the word.  The words after the last mark are written again by the model; they still have to agree with
    the committed text before anything more is committed (_extend_committed)."""
    for i in range(len(committed) - 1, -1, -1):
        if unicodedata.category(committed[i])[0] == 'P': return committed[:i + 1]
    return ''


class _IncrementalEncoder:
    """Encodes each new piece of a live recording once (#22).  The acoustic encoder is chunk-causal, so its stateful reference path
    (encoder.ICEEncoder.encode_chunk) gives the embeddings of all audio so far without re-encoding the past: the cost of a 640 ms
    step no longer grows with the length of the recording."""

    def __init__(self, core, task: str, device, modules=None):
        """modules: (encoder, bridge) to run instead of core's, e.g. CPU copies (see BlackBearASR._stream_modules)"""
        from .training.text import TASKS
        from .types import InstructionState
        text, controls = TASKS[task]
        self.encoder, self.bridge = modules or (core.encoder, core.bridge)
        dev = next(self.encoder.parameters()).device
        with torch.no_grad(): tokens = core.conditioner(text or '', controls).acoustic_tokens.to(dev)
        self.instruction = InstructionState(tokens, None, {}, task, '')
        self.device, self.out_device = dev, torch.device(device)
        self.state = self.encoder.initial_state(SAMPLE_RATE); self.parts = []

    @torch.no_grad()
    def feed(self, wave: np.ndarray, final: bool = False) -> torch.Tensor:
        """int16 16 kHz samples that follow the previous call -> the audio embeddings they add, [1, n, lm_dim]"""
        x = torch.from_numpy(np.asarray(wave, dtype=np.int16)).to(self.device).float() / 32768.
        new = [self.bridge.layers(chunk.h12.values) * self.bridge.scale
               for chunk in self.encoder.encode_chunk(x, self.state, self.instruction, final) if chunk.h12.values.shape[1]]
        self.parts += new
        return self._join(new)

    def push(self, wave: np.ndarray, final: bool = False) -> torch.Tensor:
        """feed(), but returns the audio embeddings of everything so far"""
        self.feed(wave, final)
        if len(self.parts) > 1: self.parts = [torch.cat(self.parts, 1)]
        return self._join(self.parts)

    def _join(self, parts: list) -> torch.Tensor:
        if not parts: return torch.zeros(1, 0, self.bridge.layers[-1].out_features, device=self.out_device)
        return (parts[0] if len(parts) == 1 else torch.cat(parts, 1)).to(self.out_device)


class BlackBearASR:
    """Greedy decoding through the fine-tuned Barbet, with the repetition guard used for every reported number."""

    def __init__(self, core, device, mlx_lm=None, mlx_encoder=None, ctc_tokenizer=None):
        self.core = core; self.device = torch.device(device)
        self.mlx_lm = mlx_lm      # BarbetMLX when decoding on Apple Silicon (decoder='mlx'), else None
        self.mlx_encoder = mlx_encoder      # MLXEncoder when encoding on Apple Silicon (encoder='mlx'), else None
        self.ctc_tokenizer = ctc_tokenizer      # vocabulary of the CTC head, for joint=True; None when the folder has no acoustic_tokenizer.json

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(cls, path_or_repo: str, device: str | None = None, revision: str | None = None, token: str | None = None,
                        decoder: str = 'torch', mlx_dtype: str = 'bfloat16', mlx_quantize: int | None = 8, encoder: str = 'torch') -> 'BlackBearASR':
        """token: Hugging Face token for the gated repo (default: HF_TOKEN / the cached login)
        decoder: 'torch' (default) or 'mlx' - run the Barbet decoder with MLX on Apple Silicon (pip install mlx). The acoustic
        encoder stays in PyTorch and defaults to the MPS GPU. mlx_dtype / mlx_quantize: weights and activations of the MLX
        decoder; bfloat16 with 8-bit linear layers by default, mlx_quantize=None keeps them unquantized, 4 is faster but less exact.
        encoder: 'torch' (default) or 'mlx' - also run the acoustic encoder with MLX (needs decoder='mlx'; the PyTorch side then stays on
        the CPU and nothing runs on MPS). PyTorch MPS keeps a block of GPU memory per distinct input length and never frees it, which
        grows a long-running process (server) steadily; the MLX encoder does not."""
        if decoder not in ('torch', 'mlx'): raise ValueError("decoder must be 'torch' or 'mlx'")
        if encoder not in ('torch', 'mlx'): raise ValueError("encoder must be 'torch' or 'mlx'")
        if encoder == 'mlx' and decoder != 'mlx': raise ValueError("encoder='mlx' needs decoder='mlx'")
        if encoder == 'mlx' and device is not None and str(device) != 'cpu': raise ValueError("encoder='mlx' keeps the PyTorch side on the CPU: leave device unset or use 'cpu'")
        from safetensors.torch import load_file
        from .checkpoint_loader import load_barbet
        from .config import ICEConfig
        from .model import BlackBearICE
        from .training.twtrain import Core
        path = Path(path_or_repo)
        if not path.exists():
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(str(path_or_repo), revision=revision, token=token))
        meta_file = path / 'config.json' if (path / 'config.json').exists() else path / 'blackbear_asr.json'
        meta = json.loads(meta_file.read_text(encoding='utf-8'))
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else ('mps' if decoder == 'mlx' and torch.backends.mps.is_available() else 'cpu')
            if encoder == 'mlx': device = 'cpu'
        cfg = ICEConfig.load(path / 'encoder_config.yaml')
        lm, tok = load_barbet(path / 'barbet')
        ice = BlackBearICE(cfg, lm, tok)
        ice.load_acoustic_state_dict(load_file(str(path / 'acoustic.safetensors')))
        core = Core(ice, 's3', meta['loss'], lm='full', lm_checkpoint=False)
        aux = path / 'aux.safetensors'
        if aux.exists(): core.aux.load_state_dict(load_file(str(aux)))
        lm.lm_head.weight = lm.model.embed_tokens.weight          # tied output head (stored once)
        core.requires_grad_(False); lm.requires_grad_(False)
        mlx_lm = None
        if decoder == 'mlx':
            from .mlx_barbet import BarbetMLX
            mlx_lm = BarbetMLX.from_pretrained(str(path / 'barbet'), dtype=mlx_dtype, quantize=mlx_quantize)
            # The encoder only needs Barbet's token embeddings (instruction conditioner); free the PyTorch decoder layers.
            lm.model.layers = torch.nn.ModuleList()
        core.to(device).eval(); lm.to(device).eval()
        mlx_encoder = None
        if encoder == 'mlx':
            from .mlx_encoder import MLXEncoder, release_torch
            mlx_encoder = MLXEncoder.from_core(core); release_torch(core)      # the PyTorch encoder, bridge and embeddings are not needed any more
        ctc_tokenizer = None
        if (path / 'acoustic_tokenizer.json').exists():
            from .data.tokenizer import AcousticTokenizer
            ctc_tokenizer = AcousticTokenizer.load(path / 'acoustic_tokenizer.json')
        return cls(core, device, mlx_lm, mlx_encoder, ctc_tokenizer)

    # ------------------------------------------------------------------ building blocks
    @torch.no_grad()
    def _audio_embeddings(self, wave: np.ndarray, task: str):
        """int16 16 kHz -> the 12.5 Hz audio embeddings that Barbet reads (one per 80 ms)"""
        if self.mlx_encoder is not None: return torch.from_numpy(np.array(self.mlx_encoder.encode(wave, task)))
        core = self.core; w = torch.from_numpy(wave)[None]
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            out = core.encode(w, torch.tensor([w.shape[1]]), SAMPLE_RATE, [task])
            return core.bridge.layers(out['h12'][:, :int(out['n12'][0])]) * core.bridge.scale

    @torch.no_grad()
    def _decode(self, audio, instruction: str, max_new_tokens: int = 448, loop_guard: bool = True, answer: str = '', cache=None) -> str:
        """answer: text the reply is forced to start with (stream() passes the committed text, so only the rest is generated)
        cache: decoder state that already holds the instruction and the audio (stream_decoder.py); audio is not read then"""
        from .training.twtrain import loops
        if self.mlx_lm is not None: return self._decode_mlx(audio, instruction, max_new_tokens, loop_guard, answer)
        core = self.core; lm, tok = core.ice.barbet, core.ice.tokenizer; emb = lm.model.embed_tokens; dev = emb.weight.device
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            pre = emb(torch.tensor([core.prefix(instruction)], device=dev))
            suf = emb(torch.tensor([core.suffix + tok.encode(answer, add_special_tokens=False)], device=dev))
            values = suf if cache is not None else torch.cat([pre, audio.to(pre.dtype), suf], 1); ids = []
            for _ in range(max_new_tokens):
                res = lm.model(inputs_embeds=values, past_key_values=cache, use_cache=True, return_dict=True)
                logits = lm.lm_head(res.last_hidden_state[:, -1]).float(); logits[:, len(tok):] = -torch.inf
                t = int(logits.argmax(-1)); cache = res.past_key_values
                if t == tok.eos_token_id: break
                ids.append(t); values = emb(torch.tensor([[t]], device=dev))
                loop = loops(ids) if loop_guard else None
                if loop: ids = ids[:len(ids) - loop[0] * (loop[1] - 1)]; break
        return _join_answer(answer, tok.decode(ids, skip_special_tokens=True))

    def _decode_mlx(self, audio, instruction: str, max_new_tokens: int, loop_guard: bool, answer: str = '') -> str:
        """Same greedy loop and repetition guard as _decode, with Barbet running in MLX."""
        import mlx.core as mx
        from .training.twtrain import loops
        core = self.core; tok = core.ice.tokenizer; m = self.mlx_lm
        pre = m.embed_tokens(mx.array([core.prefix(instruction)])); suf = m.embed_tokens(mx.array([core.suffix + tok.encode(answer, add_special_tokens=False)]))
        a = mx.array(audio.detach().float().cpu().numpy()).astype(pre.dtype)
        cache = m.make_cache(); n = len(tok)
        hidden = m(mx.concatenate([pre, a, suf], axis=1), cache)[:, -1]
        ids = []
        for _ in range(max_new_tokens):
            t = int(mx.argmax(m.logits(hidden)[:, :n], axis=-1).item())
            if t == tok.eos_token_id: break
            ids.append(t)
            loop = loops(ids) if loop_guard else None
            if loop: ids = ids[:len(ids) - loop[0] * (loop[1] - 1)]; break
            hidden = m(m.embed_tokens(mx.array([[t]])), cache)[:, -1]
        return _join_answer(answer, tok.decode(ids, skip_special_tokens=True))

    def _decode_joint(self, wave: np.ndarray, helper, punctuation: bool, max_new_tokens: int) -> dict:
        """One window with joint decoding -> {'text', 'doubt' (nats per token), 'helped' (the text is the helper's)}"""
        from .joint import choose, readings
        from .training.text import ctc_text
        plain = TRANSCRIBE['asr_zh'] + NO_PUNCT
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            best, doubt, unsure = choose(readings(self.core, self.ctc_tokenizer, wave, 'asr_zh', TRANSCRIBE['asr_zh'], plain, max_new_tokens=max_new_tokens))
        out = {'text': best.text, 'doubt': round(doubt, 3), 'helped': False}
        if helper is not None and unsure:
            text = helper(wave).strip()
            if text: out.update(text=text, helped=True)
        if not punctuation and out['text'] != NO_SPEECH: out['text'] = ctc_text(out['text'])
        return out

    # ------------------------------------------------------------------ public API
    def transcribe(self, audio, sample_rate: int | None = None, language: str = 'zh', hotwords: Iterable[str] | None = None,
                   draft: str | None = None, punctuation: bool = True, json_output: bool = False, instruction: str | None = None,
                   max_new_tokens: int = 448, normalize: bool = False, joint: bool = False, helper: Callable[[np.ndarray], str] | None = None) -> str:
        """language: zh (Taiwanese Mandarin), nan (Taiwanese Hokkien -> Mandarin-character subtitles), auto, hak, en, ja.
        en / ja / hak are experimental (see the model card).  Returns '（沒有語音）' when the recording holds no speech.
        Recordings longer than 30 s are cut at pauses into windows of at most 25 s (split_at_pauses) and the texts are joined;
        segments() returns them one by one with their times.  A draft cannot be split, so draft= needs a recording of at most 30 s.
        hotwords: words that may occur.  They fix spelling, not hearing: the model also writes listed words that were not spoken.
        Give a short list per window, keep numbers out, and compare with a run without hotwords (warnings are raised otherwise).
        normalize: dynamic loudness normalization first (normalize_loudness; needs ffmpeg).  For quiet, far-field recordings.
        joint: beam search whose readings are re-ranked with the CTC head: fewer errors, several times slower.  Taiwanese Mandarin only,
        without hotwords, draft, json_output or instruction, and not with the MLX decoder.
        helper: a second recognizer, a function from an int16 16 kHz waveform to text such as joint.Qwen3ASRHelper.  It is asked only about
        the windows Barbet is unsure about; turns joint on."""
        segs = self.segments(audio, sample_rate, language, hotwords, draft, punctuation, json_output, instruction, max_new_tokens, normalize, joint, helper)
        texts = [x['text'] for x in segs if x['text'] != NO_SPEECH]
        if not texts: return NO_SPEECH
        return texts[0] if len(texts) == 1 else ('' if punctuation and language != 'en' else ' ').join(texts)

    def segments(self, audio, sample_rate: int | None = None, language: str = 'zh', hotwords: Iterable[str] | None = None,
                 draft: str | None = None, punctuation: bool = True, json_output: bool = False, instruction: str | None = None,
                 max_new_tokens: int = 448, normalize: bool = False, joint: bool = False, helper: Callable[[np.ndarray], str] | None = None) -> list[dict]:
        """Like transcribe(), one dict per window: {'start', 'end' (seconds), 'text'}.  A recording of at most 30 s is one window.
        hotwords may also be a dict {window index: [words]}, so that every window gets the words of its own topic.
        With joint or helper every dict also has 'doubt' (nats per token; above 0.2 Barbet is unsure) and 'helped' (the text is the helper's)."""
        if language not in LANGUAGE_TASK: raise ValueError(f'language must be one of {sorted(LANGUAGE_TASK)}')
        joint = joint or helper is not None
        if joint:
            if language != 'zh' or hotwords or draft is not None or json_output or instruction is not None:
                raise ValueError("joint= and helper= work with language='zh' only, without hotwords, draft, json_output or instruction")
            if self.mlx_lm is not None: raise ValueError("joint= and helper= need decoder='torch'")
            if self.ctc_tokenizer is None: raise ValueError('joint= and helper= need acoustic_tokenizer.json in the model folder')
        wave = load_audio(audio, sample_rate)
        if normalize: wave = normalize_loudness(wave)
        spans = [(0, len(wave))] if len(wave) <= SINGLE_PASS_SECONDS * SAMPLE_RATE else split_at_pauses(wave)
        if draft is not None and len(spans) > 1:
            raise ValueError('draft= needs a recording of at most 30 s: cut it with split_at_pauses() and pass one draft per window')
        per_window = isinstance(hotwords, dict)
        if not per_window:
            words = [w.strip() for w in (hotwords or []) if w and w.strip()]
            if words and draft is None and instruction is None: _check_hotwords(words)
        pad = int(WINDOW_PAD * SAMPLE_RATE); out = []
        for i, (a, b) in enumerate(spans):
            if per_window:
                words = [w.strip() for w in (hotwords.get(i) or hotwords.get(str(i)) or []) if w and w.strip()]
                if words and draft is None and instruction is None: _check_hotwords(words)
            task, ins = self._instruction(language, words, draft, punctuation, json_output, instruction)
            piece = wave[max(0, a - pad):min(len(wave), b + pad)] if len(spans) > 1 else wave
            seg = {'start': round(a / SAMPLE_RATE, 2), 'end': round(b / SAMPLE_RATE, 2)}
            out.append(seg | (self._decode_joint(piece, helper, punctuation, max_new_tokens) if joint
                              else {'text': self._decode(self._audio_embeddings(piece, task), ins, max_new_tokens)}))
        return out

    @staticmethod
    def _instruction(language, words, draft, punctuation, json_output, instruction) -> tuple[str, str]:
        """(encoder task, instruction text) exactly as before: the instruction texts the model was trained with"""
        task = LANGUAGE_TASK[language]
        if instruction is not None: return task, instruction
        if draft is not None: return 'correct', CORRECT.format(draft)
        instruction = TRANSCRIBE[task]
        if not punctuation: instruction += NO_PUNCT
        if json_output: instruction += JSON_OUT
        if words: instruction += HOTWORDS.format('、'.join(words))
        return task, instruction

    def ask(self, audio, question: str, sample_rate: int | None = None, max_new_tokens: int = 256) -> str:
        """A question about the recording, e.g. 這段音訊有沒有提到「老師」？ / 這段音訊是什麼語言？ / 說話者的音高大約多少？ /
        這段音訊有幾位說話者？有沒有人同時說話？  Keyword questions use the encoder controls of the keyword task, the rest those of
        the description tasks.  Free description (emotion, environment ...) is not verified: treat the answer as a hint."""
        task = 'qa_speech' if ('有沒有提到' in question or '是否出現' in question) else 'describe'
        return self._decode(self._audio_embeddings(load_audio(audio, sample_rate), task), question, max_new_tokens)

    def _stream_modules(self):
        """On Apple MPS the step-by-step encoder runs many small operations, which is slower there than on the CPU (Mac test of #22:
        real-time factor 1.34 on MPS, 0.84 on the CPU).  So it runs on a CPU copy of the encoder and bridge, made once."""
        if self.device.type != 'mps': return None
        if getattr(self, '_cpu_stream', None) is None:
            import copy
            self._cpu_stream = (copy.deepcopy(self.core.encoder).float().cpu().eval(), copy.deepcopy(self.core.bridge).float().cpu().eval())
        return self._cpu_stream

    def stream(self, audio, sample_rate: int | None = None, language: str = 'zh', chunks: Iterable[np.ndarray] | None = None,
               incremental: bool = True, decoder_cache: bool = True) -> Iterator[dict]:
        """Live captions.  Feed a whole recording (it is replayed chunk by chunk) or an iterator of int16 16 kHz chunks of any size.
        After every 640 ms the model writes a partial transcript; text that two consecutive partials agree on is committed and never
        revised while audio keeps coming (local agreement).  When the input ends, the whole recording is transcribed once more and that
        offline transcript is the final result; it can differ slightly from the committed text (punctuation, a corrected word).
        Yields {'committed', 'partial', 'final'}; 'final' is set only on the last event.
        Cost (#22): each 640 ms of audio is encoded once (the encoder is chunk-causal and keeps its state), and each partial starts from
        the committed text up to its last punctuation mark, so only the rest is generated.
        Barbet also keeps its state over the audio it has read (#35), so a step reads only the new audio; what still grows is mainly the
        committed text, read again after the audio at every step.  decoder_cache=False reads all audio again at every step (the behaviour before
        #35); decoder='mlx' always works that way.
        incremental=False re-encodes all audio so far at every step and rewrites the whole partial (the behaviour before #22);
        encoder='mlx' always works that way."""
        task = LANGUAGE_TASK[language]; step = int(CHUNK_SECONDS * SAMPLE_RATE)
        if chunks is None:
            wave = load_audio(audio, sample_rate); chunks = (wave[i:i + step] for i in range(0, len(wave), step))
        inc = _IncrementalEncoder(self.core, task, self.device, self._stream_modules()) if incremental and self.mlx_encoder is None else None
        from .stream_decoder import StreamDecoder
        dec = StreamDecoder(self, STREAM) if inc is not None and decoder_cache and self.mlx_lm is None else None
        buf = np.zeros(0, dtype=np.int16); done = 0; committed = prev = ''
        for c in chunks:
            buf = np.concatenate([buf, np.asarray(c, dtype=np.int16)])
            while len(buf) - done >= step:
                if dec is not None:
                    dec.feed(inc.feed(buf[done:done + step])); buf = buf[done + step:]; done = 0
                    part = dec.partial(160, answer=_forced_start(committed))
                elif inc is not None:
                    emb = inc.push(buf[done:done + step]); buf = buf[done + step:]; done = 0
                    part = self._decode(emb, STREAM, 160, answer=_forced_start(committed))
                else:
                    done += step
                    part = self._decode(self._audio_embeddings(buf[:done], task), STREAM, 160)
                if language in ('zh', 'nan', 'hak') and _mostly_latin(part): part = ''   # early partials of very short input can drift into English
                committed = _extend_committed(committed, prev, part)
                prev = part
                yield {'committed': committed, 'partial': part, 'final': None}
        dec = None      # frees the decoder state: the final transcript has its own instruction and reads everything again
        if inc is not None:
            emb = inc.push(buf, final=True)
            full = self._decode(emb, TRANSCRIBE[task]) if inc.state.frontend.seen_samples else NO_SPEECH
        else:
            full = self._decode(self._audio_embeddings(buf, task), TRANSCRIBE[task]) if len(buf) else NO_SPEECH
        final = full    # splicing committed + offline duplicated text whenever they disagreed on punctuation or a word
        yield {'committed': final, 'partial': '', 'final': final}
