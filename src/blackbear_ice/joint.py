"""Joint decoding: Barbet and the CTC head score the same readings, and a second recognizer is asked only when Barbet is unsure.

    asr.transcribe("a.wav", joint=True)                       # beam search, re-ranked with the CTC head; no extra model
    helper = Qwen3ASRHelper.from_pretrained()                  # Qwen/Qwen3-ASR-1.7B-hf, Apache 2.0
    asr.transcribe("a.wav", helper=helper)                    # the same, plus the helper on the recordings Barbet is unsure about

1. Barbet proposes readings by beam search (the greedy text is always one of them).
2. Every reading gets three scores: lm = log p of Barbet given the audio, prior = log p of Barbet without any audio, ctc = log p of
   the CTC head.  The best sum wins.  prior and ctc help little alone; together they act as a second recognizer that costs nothing.
3. Barbet knows when it did not hear: the log-probability per token of its best reading is then low.  Barbet and the CTC head share one
   encoder and miss the same recordings, so only an independent recognizer can repair those.  Asking it about every recording is worse:
   it also overwrites readings that were right.
4. When Barbet's greedy text says that nobody speaks, that answer stands: other recognizers tend to write something anyway.

The weights were fitted on the Common Voice 22 zh-TW dev set (read Mandarin).  A sentence with Latin letters needs much more doubt before
the helper is asked, because the helper writes Mandarin-English lectures less well than Barbet does."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

NO_SPEECH = '（沒有語音）'      # as in api.py
WEIGHTS = dict(prior=.326, ctc=.222, n=1.115, m=1.302)     # added to lm; n, m = tokens of Barbet / of the CTC head
UNSURE = .2              # nats per token: Barbet is unsure above this (.1 to .35 give nearly the same error rate on 1,500 test clips)
UNSURE_LATIN = 1.0       # the same for a sentence with Latin letters
CTC_FLOOR = -100.        # a reading that the CTC head cannot align does not lose more than this
BEAM = 8


@dataclass
class Reading:
    text: str                # as Barbet writes it, with punctuation
    plain: str               # without punctuation: what is scored
    lm: float = 0.; prior: float = 0.; ctc: float = CTC_FLOOR; n: int = 0; m: int = 0

    @property
    def score(self) -> float:
        w = WEIGHTS; return self.lm + w['prior'] * self.prior + w['ctc'] * self.ctc + w['n'] * self.n + w['m'] * self.m


def choose(readings: list[Reading]) -> tuple[Reading, float, bool]:
    """-> (best reading, doubt in nats per token, is Barbet unsure)"""
    best = max(readings, key=lambda r: r.score); top = max(readings, key=lambda r: r.lm); doubt = max(0., -top.lm / max(1, top.n))
    return best, doubt, doubt > (UNSURE_LATIN if re.search('[A-Za-z]', best.plain) else UNSURE)


def beam_search(core, audio, instruction: str, width: int = BEAM, max_new_tokens: int = 448) -> list[str]:
    """Greedy text first, then the finished readings of a beam search, best first.  Row 0 of the batch follows the greedy path.
    When the greedy text says that nobody speaks, it is the only reading."""
    from .training.twtrain import loops
    lm, tok = core.ice.barbet, core.ice.tokenizer; emb = lm.model.embed_tokens; dev = emb.weight.device; V, eos = len(tok), tok.eos_token_id
    pre = emb(torch.tensor([core.prefix(instruction)], device=dev)); suf = emb(torch.tensor([core.suffix], device=dev))
    out = lm.model(inputs_embeds=torch.cat([pre, audio.to(pre.dtype), suf], 1), use_cache=True, return_dict=True); cache = out.past_key_values
    logp = lm.lm_head(out.last_hidden_state[:, -1]).float()[:, :V].log_softmax(-1).expand(width + 1, -1); cache.reorder_cache(torch.zeros(width + 1, dtype=torch.long, device=dev))
    greedy, greedy_done = [], False; live = [([], 0.)] + [([], -math.inf)] * (width - 1); done = []
    for _ in range(max_new_tokens):
        if not greedy_done:
            t = int(logp[0].argmax())
            if t == eos: greedy_done = True
            else:
                greedy.append(t); loop = loops(greedy)
                if loop: greedy = greedy[:len(greedy) - loop[0] * (loop[1] - 1)]; greedy_done = True
            if greedy_done and tok.decode(greedy, skip_special_tokens=True).strip() == NO_SPEECH: return [NO_SPEECH]
        total = logp[1:] + torch.tensor([s for _, s in live], device=dev)[:, None]; value, index = total.flatten().topk(2 * width); new, parent = [], []
        for s, j in zip(value.tolist(), index.tolist()):
            if s == -math.inf: continue
            ids, t = live[j // V][0], j % V
            if t == eos: done.append((ids, s))
            elif len(new) < width and not loops(ids + [t]): new.append((ids + [t], s)); parent.append(j // V)
        done = sorted(done, key=lambda x: -x[1])[:width]
        if not new or (len(done) == width and new[0][1] < done[-1][1]):      # no live reading can enter the list any more
            if greedy_done: break
            new, parent = [([eos], -math.inf)], [0]
        while len(new) < width: new.append(([eos], -math.inf)); parent.append(0)
        live = new; cache.reorder_cache(torch.tensor([0] + [p + 1 for p in parent], device=dev))
        last = torch.tensor([[greedy[-1] if greedy and not greedy_done else eos]] + [[ids[-1]] for ids, _ in live], device=dev)
        logp = lm.lm_head(lm.model(inputs_embeds=emb(last), past_key_values=cache, use_cache=True, return_dict=True).last_hidden_state[:, -1]).float()[:, :V].log_softmax(-1)
    return [tok.decode(ids, skip_special_tokens=True).strip() for ids in [greedy] + [ids for ids, _ in done]]


def lm_scores(core, audio, instruction: str, texts: list[str]) -> list[tuple[float, int]]:
    """(log p, tokens) of every text through Barbet, end of text included.  The shared prompt is read once."""
    lm, tok = core.ice.barbet, core.ice.tokenizer; emb = lm.model.embed_tokens; dev = emb.weight.device; s = len(core.suffix)
    target = [tok.encode(t, add_special_tokens=False) + [tok.eos_token_id] for t in texts]; width = max(map(len, target)); ids = torch.zeros((len(texts), s + width), dtype=torch.long)
    for i, t in enumerate(target): ids[i, :s] = torch.tensor(core.suffix); ids[i, s:s + len(t)] = torch.tensor(t)
    ids = ids.to(dev); pre = emb(torch.tensor([core.prefix(instruction)], device=dev))
    cache = lm.model(inputs_embeds=torch.cat([pre, audio.to(pre.dtype)], 1), use_cache=True, return_dict=True).past_key_values; cache.reorder_cache(torch.zeros(len(texts), dtype=torch.long, device=dev))
    hidden = lm.model(inputs_embeds=emb(ids), past_key_values=cache, use_cache=True, return_dict=True).last_hidden_state[:, s - 1:-1]
    nll = F.cross_entropy(lm.lm_head(hidden).float().transpose(1, 2), ids[:, s:], reduction='none')
    return [(-float(nll[i, :len(t)].sum()), len(t)) for i, t in enumerate(target)]


def ctc_scores(logp, targets: list[list[int]]) -> list[float]:
    """log p of every token sequence under the CTC head (all alignments), not below CTC_FLOOR"""
    n = len(targets); length = torch.tensor([len(t) for t in targets]); y = torch.zeros(n, max(1, int(length.max())), dtype=torch.long)
    for i, t in enumerate(targets): y[i, :len(t)] = torch.tensor(t, dtype=torch.long)
    logp = logp.float().cpu(); s = -F.ctc_loss(logp[:, None].expand(-1, n, -1), y, torch.full((n,), len(logp)), length, reduction='none')
    return [max(CTC_FLOOR, v) if math.isfinite(v) else CTC_FLOOR for v in s.tolist()]


@torch.no_grad()
def readings(core, ctc_tokenizer, wave: np.ndarray, task: str, instruction: str, plain_instruction: str, width: int = BEAM, max_new_tokens: int = 448) -> list[Reading]:
    """int16 16 kHz -> the scored readings of one window"""
    from .training.text import ctc_text
    out = core.encode(torch.from_numpy(wave)[None], torch.tensor([len(wave)]), 16000, [task]); audio = core.bridge.layers(out['h12'][:, :int(out['n12'][0])]) * core.bridge.scale
    logp = core.heads.ctc(out['h50'][0, :int(out['n50'][0])]).float().log_softmax(-1); found = {}
    texts = beam_search(core, audio, instruction, width, max_new_tokens)
    if texts == [NO_SPEECH]: return [Reading(NO_SPEECH, '')]      # the scores compare what was said; without speech they pick noise words
    for t in texts: found.setdefault(ctc_text(t), t)
    plain = list(found); lm = lm_scores(core, audio, plain_instruction, plain); prior = lm_scores(core, audio[:, :0], plain_instruction, plain)
    ids = [ctc_tokenizer.encode(t) for t in plain]; ctc = ctc_scores(logp, ids)
    return [Reading(found[t], t, a[0], b[0], c, a[1], len(i)) for t, a, b, c, i in zip(plain, lm, prior, ctc, ids)]


class Qwen3ASRHelper:
    """Qwen3-ASR as the second recognizer, through the implementation that ships with transformers.  A helper is any function from an int16
    16 kHz waveform to text, so another recognizer can take its place; it helps only if it does not share the encoder of BlackBear-ASR."""
    REPO = 'Qwen/Qwen3-ASR-1.7B-hf'; REVISION = 'bcd2b5b7f32b480ab5790554cfa8347f246a14f3'       # the version that was measured
    PROMPT = '<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage Chinese<asr_text>'

    def __init__(self, model, processor):
        self.model, self.processor = model, processor

    @classmethod
    def from_pretrained(cls, path_or_repo: str = REPO, device: str | None = None, dtype=torch.bfloat16, revision: str | None = None) -> 'Qwen3ASRHelper':
        from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
        kw = dict(revision=revision or cls.REVISION) if path_or_repo == cls.REPO else dict(revision=revision) if revision else {}
        model = Qwen3ASRForConditionalGeneration.from_pretrained(path_or_repo, dtype=dtype, **kw)
        return cls(model.to(device or ('cuda' if torch.cuda.is_available() else 'cpu')).eval(), AutoProcessor.from_pretrained(path_or_repo, **kw))

    @torch.no_grad()
    def __call__(self, wave: np.ndarray, max_new_tokens: int = 448) -> str:
        from .training.trad import to_traditional
        x = self.processor(text=[self.PROMPT], audio=[wave.astype(np.float32) / 32768], return_tensors='pt').to(self.model.device, self.model.dtype)
        y = self.model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)[0, x['input_ids'].shape[1]:]
        return to_traditional(self.processor.tokenizer.decode(y, skip_special_tokens=True).strip())
