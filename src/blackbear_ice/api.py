"""BlackBear-ASR: public inference API.

    from blackbear_ice.api import BlackBearASR
    asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr")      # or a local folder made by scripts/export_release.py
    asr.transcribe("audio.wav")                                          # Taiwanese Mandarin, with punctuation
    asr.transcribe("audio.wav", language="nan")                          # Taiwanese Hokkien -> Mandarin-character subtitles
    asr.transcribe("audio.wav", hotwords=["台積電", "黃仁勳"])            # words that may occur
    asr.transcribe("audio.wav", draft="另一個辨識器的輸出")                # correct a draft against the audio
    asr.ask("audio.wav", "這段音訊有沒有提到「老師」？")                    # free question about the recording
    for event in asr.stream("audio.wav"): print(event)                   # live captions, one event per 640 ms chunk

The release folder holds:
    config.json                 what this file needs to rebuild the model (no training metadata); the Hub counts
                                downloads by this file, so it must stay at the top level
    blackbear_asr.json          same content, kept for code released before config.json existed
    encoder_config.yaml         acoustic encoder (ICEConfig)
    acoustic.safetensors        encoder, conditioner, bridge and CTC heads
    aux.safetensors             auxiliary heads (prosody / speaker); not needed for text output, kept so that fine-tuning can resume them
    acoustic_tokenizer.json     CTC vocabulary of the acoustic heads (fine-tuning and diagnostics only)
    barbet/                     the fine-tuned Barbet language model: code, config, tokenizer, model.safetensors
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Iterable, Iterator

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
    def push(self, wave: np.ndarray, final: bool = False) -> torch.Tensor:
        """int16 16 kHz samples that follow the previous push -> audio embeddings of everything pushed so far, [1, n, lm_dim]"""
        x = torch.from_numpy(np.asarray(wave, dtype=np.int16)).to(self.device).float() / 32768.
        for chunk in self.encoder.encode_chunk(x, self.state, self.instruction, final):
            if chunk.h12.values.shape[1]: self.parts.append(self.bridge.layers(chunk.h12.values) * self.bridge.scale)
        if not self.parts: return torch.zeros(1, 0, self.bridge.layers[-1].out_features, device=self.out_device)
        if len(self.parts) > 1: self.parts = [torch.cat(self.parts, 1)]
        return self.parts[0].to(self.out_device)


class BlackBearASR:
    """Greedy decoding through the fine-tuned Barbet, with the repetition guard used for every reported number."""

    def __init__(self, core, device, mlx_lm=None, mlx_encoder=None):
        self.core = core; self.device = torch.device(device)
        self.mlx_lm = mlx_lm      # BarbetMLX when decoding on Apple Silicon (decoder='mlx'), else None
        self.mlx_encoder = mlx_encoder      # MLXEncoder when encoding on Apple Silicon (encoder='mlx'), else None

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
        return cls(core, device, mlx_lm, mlx_encoder)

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
    def _decode(self, audio, instruction: str, max_new_tokens: int = 448, loop_guard: bool = True, answer: str = '') -> str:
        """answer: text the reply is forced to start with (stream() passes the committed text, so only the rest is generated)"""
        from .training.twtrain import loops
        if self.mlx_lm is not None: return self._decode_mlx(audio, instruction, max_new_tokens, loop_guard, answer)
        core = self.core; lm, tok = core.ice.barbet, core.ice.tokenizer; emb = lm.model.embed_tokens; dev = emb.weight.device
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            pre = emb(torch.tensor([core.prefix(instruction)], device=dev))
            suf = emb(torch.tensor([core.suffix + tok.encode(answer, add_special_tokens=False)], device=dev))
            values = torch.cat([pre, audio.to(pre.dtype), suf], 1); cache = None; ids = []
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

    # ------------------------------------------------------------------ public API
    def transcribe(self, audio, sample_rate: int | None = None, language: str = 'zh', hotwords: Iterable[str] | None = None,
                   draft: str | None = None, punctuation: bool = True, json_output: bool = False, instruction: str | None = None,
                   max_new_tokens: int = 448) -> str:
        """language: zh (Taiwanese Mandarin), nan (Taiwanese Hokkien -> Mandarin-character subtitles), auto, hak, en, ja.
        en / ja / hak are experimental (see the model card).  Returns '（沒有語音）' when the recording holds no speech."""
        if language not in LANGUAGE_TASK: raise ValueError(f'language must be one of {sorted(LANGUAGE_TASK)}')
        task = LANGUAGE_TASK[language]; wave = load_audio(audio, sample_rate)
        if instruction is None:
            if draft is not None:
                task, instruction = 'correct', CORRECT.format(draft)
            else:
                instruction = TRANSCRIBE[task]
                if not punctuation: instruction += NO_PUNCT
                if json_output: instruction += JSON_OUT
                words = [w.strip() for w in (hotwords or []) if w and w.strip()]
                if words: instruction += HOTWORDS.format('、'.join(words))
        return self._decode(self._audio_embeddings(wave, task), instruction, max_new_tokens)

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
               incremental: bool = True) -> Iterator[dict]:
        """Live captions.  Feed a whole recording (it is replayed chunk by chunk) or an iterator of int16 16 kHz chunks of any size.
        After every 640 ms the model writes a partial transcript; text that two consecutive partials agree on is committed and never
        revised while audio keeps coming (local agreement).  When the input ends, the whole recording is transcribed once more and that
        offline transcript is the final result; it can differ slightly from the committed text (punctuation, a corrected word).
        Yields {'committed', 'partial', 'final'}; 'final' is set only on the last event.
        Cost (#22): each 640 ms of audio is encoded once (the encoder is chunk-causal and keeps its state), and each partial starts from
        the committed text up to its last punctuation mark, so only the rest is generated; the time of a step no longer grows with the recording.
        incremental=False re-encodes all audio so far at every step and rewrites the whole partial (the behaviour before #22);
        encoder='mlx' always works that way."""
        task = LANGUAGE_TASK[language]; step = int(CHUNK_SECONDS * SAMPLE_RATE)
        if chunks is None:
            wave = load_audio(audio, sample_rate); chunks = (wave[i:i + step] for i in range(0, len(wave), step))
        inc = _IncrementalEncoder(self.core, task, self.device, self._stream_modules()) if incremental and self.mlx_encoder is None else None
        buf = np.zeros(0, dtype=np.int16); done = 0; committed = prev = ''
        for c in chunks:
            buf = np.concatenate([buf, np.asarray(c, dtype=np.int16)])
            while len(buf) - done >= step:
                if inc is not None:
                    emb = inc.push(buf[done:done + step]); buf = buf[done + step:]; done = 0
                    part = self._decode(emb, STREAM, 160, answer=_forced_start(committed))
                else:
                    done += step
                    part = self._decode(self._audio_embeddings(buf[:done], task), STREAM, 160)
                if language in ('zh', 'nan', 'hak') and _mostly_latin(part): part = ''   # early partials of very short input can drift into English
                committed = _extend_committed(committed, prev, part)
                prev = part
                yield {'committed': committed, 'partial': part, 'final': None}
        if inc is not None:
            emb = inc.push(buf, final=True)
            full = self._decode(emb, TRANSCRIBE[task]) if inc.state.frontend.seen_samples else NO_SPEECH
        else:
            full = self._decode(self._audio_embeddings(buf, task), TRANSCRIBE[task]) if len(buf) else NO_SPEECH
        final = full    # splicing committed + offline duplicated text whenever they disagreed on punctuation or a word
        yield {'committed': final, 'partial': '', 'final': final}
