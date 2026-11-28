"""Training core of BlackBear-ASR: losses of stage S1 / S2 on the batched forward, evaluation, checkpoints.

S1  encoder from scratch: CTC on H50 + 0.1 * CTC on the neutral anchor (SPEC section 22/23).  H50 CTC alone leaves stages B and
    C (25 / 12.5 Hz, 14 of the 18 blocks) without any gradient, so S1 here adds intermediate CTC losses on H25 and H12 through
    two TRAINING-ONLY linear heads (`aux`, stored next to the model, not part of the 220,020,023-parameter model or its export).
S2  audio-language alignment: assistant-only AR loss through the frozen Barbet (inputs_embeds autograd) + 0.3 CTC + 0.1 anchor.
"""
from torch.utils.checkpoint import checkpoint as activation_checkpoint
import json, math, os, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .batched import BatchedFrontend, encoder_forward
from .text import ctc_text, TASKS

ASR_INSTRUCTION = TASKS['asr_zh'][0]


def ctc_per_utterance(logits, n_frames, tokens, token_len):
    """heads.AcousticHeads.ctc_loss for a batch: sum over the alignment / target length, per recording.  Recordings whose
    input is shorter than the minimal alignment are excluded and counted (never zero_infinity)."""
    repeats = ((tokens[:, 1:] == tokens[:, :-1]) & (torch.arange(1, tokens.shape[1], device=tokens.device)[None] < token_len[:, None])).sum(1)
    ok = (token_len + repeats <= n_frames) & (token_len > 0)
    if not ok.any(): return logits.sum() * 0, ok
    lp = logits[ok].float().log_softmax(-1).transpose(0, 1)
    loss = F.ctc_loss(lp, tokens[ok], n_frames[ok], token_len[ok], blank=0, reduction='none', zero_infinity=False)
    return (loss / token_len[ok]).mean(), ok


def vocabulary_loss(lm, states, target, per_token=False, chunk=2048):
    """Cross entropy over Barbet's 114,944-token vocabulary without ever holding tokens x vocabulary: 2,048 target tokens at a
    time, each projection activation-checkpointed when a gradient is needed (the method of Barbet's own _chunked_shifted_loss).
    All target tokens at once cost 1.3 GiB per 1,000 tokens (bf16 logits, FP32 copy, gradient) and exhausted an 80 GB GPU on
    2026-11-20.  Returns the SUM (or the per-token values)."""
    def part(h, t, weight):
        return F.cross_entropy(F.linear(h, weight).float(), t, reduction='none' if per_token else 'sum')
    w = lm.lm_head.weight; grad = torch.is_grad_enabled() and (states.requires_grad or w.requires_grad); out = []
    for i in range(0, target.numel(), chunk):
        h, t = states[i:i + chunk], target[i:i + chunk]
        out.append(activation_checkpoint(part, h, t, w, use_reentrant=False) if grad else part(h, t, w))
    if per_token: return torch.cat(out) if out else states.new_zeros(0, dtype=torch.float32)
    return torch.stack(out).sum() if out else states.sum().float() * 0


class Core(nn.Module):
    """Trainable modules of BlackBearICE under their state_dict names + training-only aux heads.  Barbet is not a submodule."""
    def __init__(self, ice, stage, weights, grad_checkpoint=False, lora=None, lm='full', lm_checkpoint=True):
        super().__init__()
        self.encoder = ice.encoder; self.conditioner = ice.conditioner; self.bridge = ice.bridge; self.heads = ice.heads
        d, v = ice.config.model_dim, ice.config.acoustic_vocab_size
        self.aux = nn.ModuleDict({'ctc25': nn.Linear(d, v), 'ctc12': nn.Linear(d, v)})
        # 2026-11-23 (user: training must support streaming and paralinguistic information).  Created only when the run's loss weights ask
        # for them, so older checkpoints keep loading unchanged.
        #   prosody: per 12.5 Hz frame of h12, log F0 / voicing / log energy measured from the waveform (frame_prosody)
        #   speaker: two halves of one recording -> the same 192-d vector; negatives are the recordings of the OTHER ranks (other blocks, so
        #            other programmes / speakers; rows of the same block are left out as they often share the speaker)
        #   stream_fraction: share of plain transcription rows repeated with the audio cut at a 640 ms chunk boundary and the transcript
        #            cut where the CTC alignment of the H50 head says the speech of the cut audio ends (stream_rows)
        if weights.get('prosody'): self.aux['prosody'] = nn.Linear(d, 3)
        if weights.get('speaker'): self.aux['spk'] = nn.Linear(d, 192)
        self.stream_p = float(weights.get('stream_fraction', 0) or 0); self._actok = None
        import re as _re   # --set loss.x=1e-6 arrives as the STRING '1e-6' (YAML 1.1 needs a dot); numbers given as text become floats (crash of 2026-11-25 23:18)
        weights = {k: (float(v) if isinstance(v, str) and _re.fullmatch(r'[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?', v) else v) for k, v in dict(weights).items()}
        object.__setattr__(self, 'ice', ice); self.stage = stage; self.weights = dict(weights); self.grad_checkpoint = grad_checkpoint
        self.frontend = BatchedFrontend(ice.encoder.frontend); self.lora_names = []
        self.lm_mode = lm if stage == 's3' else 'frozen'
        self.lm_group_tokens = 16384   # padded positions of one Barbet forward inside a batch (length_groups); a compute chunk, not a limit on the data
        if stage != 's1' and lm_checkpoint:
            # Barbet recomputes each layer in the backward pass instead of keeping all 29 layers' activations: 0.3 MiB per token
            # instead of 2.2 (frozen) / 3.7 (fine-tuned), same speed (scripts/_lm_memory.py, 2026-11-20).  No token budget is needed.
            ice.barbet.gradient_checkpointing_enable({'use_reentrant': False})
        if self.lm_mode == 'full':
            # S3 = full fine-tuning of Barbet (user decision 2026-11-19; the SPEC's LoRA-first route is kept as lm: lora).
            # FP32 master weights and AdamW state, bf16 autocast for the activations: no small updates applied to bf16 tensors.
            ice.barbet.float(); ice.barbet.requires_grad_(True); self.barbet = ice.barbet   # registered: optimiser, DDP and state_dict see every LM weight
        if self.lm_mode == 'lora':   # SPEC 22: LoRA on the attention projections and MLP linears of Barbet (Mamba parameters untouched); everything else of the LM stays frozen
            from .lora import install_lora
            self.lora_targets = install_lora(ice.barbet, **(lora or {}))
            self.lora_names = [n for n, p in ice.barbet.named_parameters() if p.requires_grad]
            self.lora = nn.ParameterList([p for n, p in ice.barbet.named_parameters() if p.requires_grad])   # the same Parameter objects: optimiser and DDP see them here
        tok = ice.tokenizer
        self.suffix = tok.encode('\n[/audio]\n<|assistant_channel|>', add_special_tokens=False); self._prefix = {}

    def prefix(self, instruction):
        if instruction not in self._prefix:   # processor.Processor.build with history=''
            if len(self._prefix) > 50000: self._prefix.clear()
            self._prefix[instruction] = self.ice.tokenizer.encode('<|user_channel|>' + instruction + '\n' + '' + '\n[audio]\n', add_special_tokens=False)
        return self._prefix[instruction]

    def encode(self, wave, n_src, source_rate, tasks=None, spec=None):
        """tasks: one key of twdata.TASKS per recording.  The encoder is conditioned on the hard controls of the task (the routed
        perception fields); the free instruction text only reaches the language model (instruction.InstructionConditioner)."""
        device = self.heads.ctc.weight.device; tasks = tasks or ['asr_zh'] * wave.shape[0]
        wave = wave.to(device, non_blocking=True).float() / 32768.; n_src = n_src.to(device)
        mel, plan = self.frontend(wave, n_src, source_rate)
        if spec is not None and bool(spec.any()): mel = spec_augment(mel, plan.n_frames, spec)
        uniq = {t: self.conditioner(TASKS[t][0] or '', TASKS[t][1]).acoustic_tokens[0] for t in sorted(set(tasks))}
        width = max(v.shape[0] for v in uniq.values()); first = next(iter(uniq.values()))
        ins = first.new_zeros(len(tasks), width, first.shape[-1]); mask = torch.zeros(len(tasks), width, dtype=torch.bool, device=device)
        for t, v in uniq.items():
            rows = torch.tensor([i for i, x in enumerate(tasks) if x == t], device=device)
            ins[rows, :v.shape[0]] = v; mask[rows, :v.shape[0]] = True
        return encoder_forward(self.encoder, mel, plan, ins, mask, checkpoint=self.grad_checkpoint and self.training)

    @staticmethod
    def length_groups(lengths, budget):
        """Rows of one batch, sorted by the length of their language-model sequence and cut into groups whose padded size
        (rows x longest) stays under `budget`; a row longer than the budget is a group of its own.  Nothing is dropped or
        truncated: this only decides which rows are padded together (see lm_loss)."""
        order = sorted(range(len(lengths)), key=lambda i: lengths[i]); groups = []; cur = []
        for i in order:   # ascending: the row that is added is the longest of its group
            if cur and (len(cur) + 1) * lengths[i] > budget: groups.append(cur); cur = []
            cur.append(i)
        if cur: groups.append(cur)
        return groups

    def lm_loss(self, out, texts, instructions=None, per_row=False):
        """Assistant-only AR loss through Barbet.  The batch was formed by AUDIO length; the language-model sequences
        (instruction + audio + target) of its rows can differ by a factor of 30 (160 clips of 2 s, one of them with a 2,000-token
        answer).  One padded forward of all rows then computes 300,000 positions of which 95 % are padding and ran out of 80 GB
        (2026-11-20).  So Barbet is run on length groups of the batch: same rows, same loss (padding is masked and the model is
        causal, so a row's result does not depend on its neighbours), no limit on the length of any row."""
        lm, tok = self.ice.barbet, self.ice.tokenizer; emb_table = lm.model.embed_tokens; device = out['h12'].device
        audio = self.bridge.layers(out['h12']) * self.bridge.scale; n12 = out['n12'].tolist()
        prefixes = [self.prefix(i) for i in (instructions or [ASR_INSTRUCTION] * len(texts))]
        targets = [tok.encode(t, add_special_tokens=False) + [tok.eos_token_id] for t in texts]
        s = len(self.suffix); lengths = [len(p) + n + s + len(t) for p, n, t in zip(prefixes, n12, targets)]
        if max(lengths) > lm.config.max_position_embeddings: raise ValueError('context overflow; no silent truncation')
        states, target, owner = [], [], []
        for rows in self.length_groups(lengths, self.lm_group_tokens):
            width = max(lengths[i] for i in rows); ids = torch.full((len(rows), width), tok.pad_token_id, dtype=torch.long); labels = torch.full_like(ids, -100)
            for k, i in enumerate(rows):
                pre, n, t = prefixes[i], n12[i], targets[i]; p = len(pre); ids[k, :p] = torch.tensor(pre); ids[k, p + n:p + n + s] = torch.tensor(self.suffix)
                ids[k, p + n + s:lengths[i]] = torch.tensor(t); labels[k, p + n + s:lengths[i]] = torch.tensor(t)
            ids = ids.to(device); labels = labels.to(device); emb = emb_table(ids); r = torch.tensor(rows, device=device)
            pos = torch.arange(width, device=device)[None]; p = torch.tensor([len(prefixes[i]) for i in rows], device=device)[:, None]; n = out['n12'][r]
            is_audio = (pos >= p) & (pos < p + n[:, None]); a = audio[r]
            emb = emb.masked_scatter(is_audio[:, :, None], a.to(emb.dtype)[torch.arange(a.shape[1], device=device)[None] < n[:, None]])
            mask = (pos < torch.tensor([lengths[i] for i in rows], device=device)[:, None]).long()
            hidden = lm.model(inputs_embeds=emb, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
            valid = labels[:, 1:] != -100; states.append(hidden[:, :-1][valid]); target.append(labels[:, 1:][valid]); owner.append(r[torch.nonzero(valid)[:, 0]])
        states = torch.cat(states); target = torch.cat(target); owner = torch.cat(owner)
        if per_row:   # summed negative log-likelihood and token count per recording (evaluation)
            nll = vocabulary_loss(lm, states, target, per_token=True)
            if per_row == 'tokens': return nll, owner   # per target token, in the order of each row's target (token_credit)
            return torch.zeros(len(texts), device=device).index_add_(0, owner, nll), torch.zeros(len(texts), dtype=torch.long, device=device).index_add_(0, owner, torch.ones_like(owner))
        return vocabulary_loss(lm, states, target) / max(1, target.numel()), int(target.numel())

    def prosody_loss(self, out, wave, n_src):
        n12 = out['n12']; f0, voiced, le, valid = frame_prosody(wave, n_src, n12); T = f0.shape[1]
        p = self.aux['prosody'](out['h12'][:, :T]).float()
        if not valid.any(): return p.sum() * 0
        v = valid & voiced; en = (le - le[valid].mean()) / le[valid].std().clamp_min(1e-3)
        lf = F.mse_loss(p[..., 0][v], (f0[v] - 5.0) / 0.35) if v.any() else p.sum() * 0
        lv = F.binary_cross_entropy_with_logits(p[..., 1][valid], voiced[valid].float()); le_ = F.mse_loss(p[..., 2][valid], en[valid])
        return lf + lv + le_

    def speaker_loss(self, out, rows_max=256, tau=0.1):
        import torch.distributed as dist
        h = out['h12'].float(); n = out['n12']; B, T = h.shape[0], h.shape[1]; assert B <= rows_max
        idx = torch.arange(T, device=h.device)[None]; half = (n // 2)[:, None]; ma = (idx < half).float(); mb = ((idx >= half) & (idx < n[:, None])).float()
        za = F.normalize(self.aux['spk']((h * ma[..., None]).sum(1) / ma.sum(1, keepdim=True).clamp_min(1)).float(), dim=-1)
        zb = F.normalize(self.aux['spk']((h * mb[..., None]).sum(1) / mb.sum(1, keepdim=True).clamp_min(1)).float(), dim=-1)
        ok = n >= 24   # at least about 1 s per half
        pad = torch.zeros(rows_max, zb.shape[1], device=h.device); pad[:B] = zb.detach(); okp = torch.zeros(rows_max, device=h.device); okp[:B] = ok.float()
        if dist.is_available() and dist.is_initialized():
            W, me = dist.get_world_size(), dist.get_rank(); zs = [torch.zeros_like(pad) for _ in range(W)]; os_ = [torch.zeros_like(okp) for _ in range(W)]
            dist.all_gather(zs, pad); dist.all_gather(os_, okp); Z = torch.cat(zs); O = torch.cat(os_)
        else: W, me, Z, O = 1, 0, pad, okp
        if not ok.any(): return (za.sum() + zb.sum()) * 0
        logits = (za @ Z.T).float() / tau; cols = torch.arange(W * rows_max, device=h.device)
        bad = (O[None] == 0) | ((cols[None] // rows_max) == me)            # empty slots and the rows of this rank's own block
        logits = logits.masked_fill(bad, float('-inf'))
        own = me * rows_max + torch.arange(B, device=h.device); logits[torch.arange(B), own] = (za * zb).sum(-1).float() / tau
        if W == 1: return (za.sum() + zb.sum()) * 0   # no negatives without other ranks
        return F.cross_entropy(logits[ok], own[ok])

    def stream_rows(self, out, tokens, token_len, texts, tasks, instructions):
        """rows for streaming: a share of the plain transcription rows again, audio cut after a random 640 ms chunk (the encoder is chunk-causal,
        so the first frames of h12 are exactly what a stream would have produced) and the transcript cut at the last token the H50 CTC
        alignment places before the cut.  Instruction: one of STREAM_INSTRUCTIONS."""
        import random, torchaudio
        from .tasks import T as TT
        if self._actok is None:
            from tokenizers import Tokenizer
            self._actok = Tokenizer.from_file(str(Path(__file__).resolve().parents[3] / 'artifacts/tw/acoustic_tokenizer.json'))
        plain = {x for v in TT['transcribe'].values() for x in v}; rng = random.Random(); sel = []
        for i, (t, ins, txt) in enumerate(zip(tasks or [], instructions or [], texts)):
            if t in ('asr_zh', 'asr_nan', 'asr_auto', 'asr_en', 'asr_ja', 'asr_hak') and ins in plain and txt and int(token_len[i]) > 0 and int(out['n12'][i]) >= 16 and rng.random() < self.stream_p: sel.append(i)
        if not sel: return out, texts, instructions, 0
        with torch.no_grad():
            lp = self.heads.ctc(out['h50'][sel]).float().log_softmax(-1)
        h12, n12, add_t, add_i = [], [], [], []
        for k, i in enumerate(sel):
            L = int(token_len[i]); n50 = int(out['n50'][i]); ids = tokens[i, :L]
            try:
                al, sc = torchaudio.functional.forced_align(lp[k:k + 1, :n50], ids[None].int(), blank=0)
                spans = torchaudio.functional.merge_tokens(al[0], sc[0].exp(), blank=0)
            except Exception: continue
            if len(spans) != L: continue
            chunks = (int(out['n12'][i]) + 7) // 8
            if chunks < 2: continue
            c = rng.randint(1, chunks - 1); cut12, cut50 = c * 8, c * 32
            heard = sum(1 for s in spans if s.end <= cut50)
            m = len(self._actok.decode(ids[:heard].tolist()).replace(' ', '')) if heard else 0
            pos = 0; cnt = 0; txt = texts[i]
            while pos < len(txt) and cnt < m:
                if ctc_text(txt[pos]).strip(): cnt += 1
                pos += 1
            h12.append(i); n12.append(cut12); add_t.append(txt[:pos]); add_i.append(STREAM_INSTRUCTIONS[rng.randrange(len(STREAM_INSTRUCTIONS))])
        if not h12: return out, texts, instructions, 0
        r = torch.tensor(h12, device=out['h12'].device)
        o = dict(out); o['h12'] = torch.cat([out['h12'], out['h12'][r]]); o['n12'] = torch.cat([out['n12'], torch.tensor(n12, device=out['n12'].device, dtype=out['n12'].dtype)])
        return o, list(texts) + add_t, list(instructions) + add_i, len(h12)

    def consistency_loss(self, out, pair):
        """Degraded copy -> its original (stop-gradient), per frame: KL(original || copy) of the H50 CTC posteriors, and 1 - cosine of the
        12.5 Hz features the language model reads.  The encoder is causal and both rows have the same number of samples, so frame i of one
        is frame i of the other.  (CR-CTC, Yao et al. 2025, uses two masked views of one input in both directions; here the target is the
        cleaner recording, as in clean-teacher / noisy-student training, because the aim is invariance to the degradation.)"""
        s = torch.nonzero(pair >= 0)[:, 0]; t = pair[s]; n50 = out['n50'][s]; n12 = out['n12'][s]
        ls = self.heads.ctc(out['h50'][s]).float().log_softmax(-1)
        with torch.no_grad(): lt = self.heads.ctc(out['h50'][t]).float().log_softmax(-1)
        m = (torch.arange(ls.shape[1], device=ls.device)[None] < n50[:, None]).float()
        kl = ((lt.exp() * (lt - ls)).sum(-1) * m).sum() / m.sum().clamp_min(1)
        m12 = (torch.arange(out['h12'].shape[1], device=ls.device)[None] < n12[:, None]).float()
        cos = 1 - F.cosine_similarity(out['h12'][s].float(), out['h12'][t].detach().float(), dim=-1)
        return kl, (cos * m12).sum() / m12.sum().clamp_min(1)

    @torch.no_grad()
    def sample_hypotheses(self, audio, instruction, n, max_new_tokens, temperature=1.0, top_k=20):
        """n continuations of one recording through Barbet: the first greedy, the others sampled (top-k).  audio: [T,D] bridge output."""
        lm, tok = self.ice.barbet, self.ice.tokenizer; emb = lm.model.embed_tokens; dev = emb.weight.device
        pre = emb(torch.tensor([self.prefix(instruction)], device=dev)); suf = emb(torch.tensor([self.suffix], device=dev))
        values = torch.cat([pre, audio[None].to(pre.dtype), suf], 1).expand(n, -1, -1); cache = None
        ids = [[] for _ in range(n)]; alive = torch.ones(n, dtype=torch.bool, device=dev)
        for _ in range(max_new_tokens):
            res = lm.model(inputs_embeds=values, past_key_values=cache, use_cache=True, return_dict=True); cache = res.past_key_values
            logits = lm.lm_head(res.last_hidden_state[:, -1]).float(); logits[:, len(tok):] = -torch.inf
            top = logits.topk(top_k, -1); pick = torch.multinomial((top.values / temperature).softmax(-1), 1)[:, 0]
            t = top.indices.gather(1, pick[:, None])[:, 0]; t[0] = logits[0].argmax(-1)
            for k in range(n):
                if alive[k]:
                    if int(t[k]) == tok.eos_token_id: alive[k] = False
                    else: ids[k].append(int(t[k]))
            if not bool(alive.any()): break
            values = emb(t[:, None])
        return [tok.decode(x, skip_special_tokens=True) for x in ids]

    def mwer_loss(self, out, texts, tasks, instructions, pair=None, tokens=None, token_len=None, tasks_ok=('asr_zh', 'asr_nan', 'asr_auto', 'asr_en', 'asr_ja', 'asr_hak')):
        """Round 12, last stage (2026-11-25, user: a final stage whose objective is the error rate, as Seed-ASR / Qwen3-ASR do): minimum
        expected error over an n-best list.  For `mwer_rows` transcription rows of the batch (degraded copies first), n hypotheses are
        written through Barbet (one greedy, the rest sampled), scored against the transcript (edit distance / reference length on
        ctc_text, the measure of the dev evaluation), and the loss is sum_h p(h) * (err(h) - mean err) with p = the model's probability of
        each hypothesis renormalised over the distinct hypotheses of the list.  A hypothesis that loops or invents text has a large error
        and loses probability; the cross-entropy loss stays on (weight ar)."""
        import random
        w = self.weights; K = int(w.get('mwer_rows', 4)); N = int(w.get('mwer_nbest', 4)); rng = random.Random(); zero = out['h12'].sum() * 0
        from .tasks import T as TT
        plain = {x for v in TT['transcribe'].values() for x in v}
        ok = [i for i, (t, x) in enumerate(zip(tasks or [], texts)) if t in tasks_ok and x and 2 <= len(ctc_text(x)) <= 120 and 12 <= int(out['n12'][i]) <= 300
              and (instructions is None or instructions[i] in plain)]
        if not ok: return zero, 0.
        rng.shuffle(ok)
        if pair is not None: ok.sort(key=lambda i: -int(pair[i] >= 0))
        grpo = w.get('mwer_mode') == 'grpo'; self.mwer_live = 0.; self.mwer_tokfrac = 0.
        if w.get('mwer_pick') == 'ctc' and tokens is not None:
            # 2026-11-25 (user: most rows are written without a mistake, so their groups carry no signal).  On the test sets 18 - 67 % of the
            # recordings are exact and the worst fifth holds 50 - 84 % of the errors.  The CTC head tells for free which rows are hard (its
            # error predicts a wrong answer of the language model with AUC 0.96, reports/tw_halluc_source.json): rows whose greedy CTC
            # reading has 8 - 80 % errors are taken, hardest first; above 80 % the transcript is more likely wrong than the model.
            with torch.no_grad(): am = self.heads.ctc(out['h50'][ok]).argmax(-1)
            score = {}
            for k, i in enumerate(ok):
                a = am[k, :int(out['n50'][i])]; a = a[torch.cat([a.new_ones(1, dtype=torch.bool), a[1:] != a[:-1]])]; a = a[a != 0].tolist(); r = tokens[i, :int(token_len[i])].tolist()
                score[i] = cer_counts(r, a)[0] / max(1, len(r))
            hard = [i for i in ok if 0.08 <= score[i] <= 0.8]; hard.sort(key=lambda i: -score[i])
            ok = hard + [i for i in ok if i not in set(hard) and score[i] < 0.08]
        if w.get('mwer_pick') == 'conf':   # without the transcript: the rows whose CTC posteriors are least sure of themselves (mean of the best probability per frame)
            with torch.no_grad(): pm = self.heads.ctc(out['h50'][ok]).float().softmax(-1).amax(-1)
            conf = {i: float(pm[k, :int(out['n50'][i])].mean()) for k, i in enumerate(ok)}; ok.sort(key=lambda i: conf[i])
        ok = ok[:K]; lm = self.ice.barbet; was = lm.training; lm.eval(); rows, hyps, errs, owner, rewards = [], [], [], [], []
        with torch.no_grad(), torch.autocast(device_type=out['h12'].device.type, dtype=torch.bfloat16, enabled=out['h12'].device.type == 'cuda'):
            spur = w.get('mwer_reward', 'true')   # spurious-reward controls (Shao et al. 2025): 'random' = reward 1 with probability 0.5, 'wrong' = scored against another recording's transcript
            for pi, i in enumerate(ok):
                audio = self.bridge.layers(out['h12'][i:i + 1, :int(out['n12'][i])])[0] * self.bridge.scale
                rt = texts[ok[(pi + 1) % len(ok)]] if spur == 'wrong' and len(ok) > 1 else texts[i]
                ref = ctc_text(rt); limit = min(200, int(len(self.ice.tokenizer.encode(texts[i], add_special_tokens=False)) * 1.6) + 12)
                seen = {}
                for h in self.sample_hypotheses(audio, instructions[i] if instructions else ASR_INSTRUCTION, N, limit, temperature=float(w.get('mwer_temperature', 1.0))):
                    if h not in seen:   # an empty answer is a hypothesis too (everything deleted)
                        d, n = cer_counts(ref, ctc_text(h)); seen[h] = (d / max(1, n), float(rng.random() < 0.5) if spur == 'random' else asr_reward(rt, h, d / max(1, n)))
                if not grpo and texts[i] not in seen: seen[texts[i]] = (0., 1.)   # the transcript itself is always in the list: the mass has somewhere right to go
                for h, (e, rw) in seen.items(): rows.append(i); hyps.append(h); errs.append(e); rewards.append(rw); owner.append(len(set(rows)) - 1)
        lm.train(was)
        if len(hyps) < 2: return zero, 0.
        if w.get('mwer_mode') in ('tok', 'reffree'):
            greedy = [errs[k] for k in range(len(rows)) if k == 0 or rows[k] != rows[k - 1]]
            return self.token_credit(out, rows, hyps, owner, texts, instructions, rewards, w['mwer_mode']), sum(greedy) / len(greedy)
        r = torch.tensor(rows, device=out['h12'].device); o = {'h12': out['h12'][r], 'n12': out['n12'][r]}
        nll, ntok = self.lm_loss(o, hyps, [instructions[i] if instructions else ASR_INSTRUCTION for i in rows], per_row=True)
        own = torch.tensor(owner, device=nll.device); e = torch.tensor(errs, device=nll.device, dtype=torch.float32); G = int(own.max()) + 1
        logp = -nll.float(); table = torch.full((G, len(hyps)), -torch.inf, device=nll.device); table[own, torch.arange(len(hyps), device=nll.device)] = logp; logz = table.logsumexp(1)
        p = (logp - logz[own]).exp(); cnt = torch.zeros(G, device=nll.device).index_add_(0, own, torch.ones_like(e))
        mean = torch.zeros(G, device=nll.device).index_add_(0, own, e) / cnt
        risk = torch.zeros(G, device=nll.device).index_add_(0, own, p * (e - mean[own]))
        greedy = [errs[k] for k in range(len(rows)) if k == 0 or rows[k] != rows[k - 1]]   # the first hypothesis of each row is the greedy one
        if grpo:
            # GRPO (Shao et al. 2024; for ASR: Shivakumar et al. 2025, Gao et al. 2025): the reward of each sampled answer relative to the
            # other answers of the same recording, (R - mean) / std, times its log-probability per token.  One on-policy step per group, so
            # the importance ratio is 1 and nothing is clipped; the cross-entropy loss on the transcript (weight ar) takes the place of the
            # KL term to the starting model.  Groups whose answers all got the same reward give no signal.
            R = torch.tensor(rewards, device=nll.device, dtype=torch.float32); mR = torch.zeros(G, device=nll.device).index_add_(0, own, R) / cnt
            sd = (torch.zeros(G, device=nll.device).index_add_(0, own, (R - mR[own]) ** 2) / cnt).sqrt()
            adv = torch.where(sd[own] > 1e-4, (R - mR[own]) / (sd[own] + 1e-4), torch.zeros_like(R)); self.mwer_live = float((sd > 1e-4).float().mean())
            return (adv * nll.float() / ntok.clamp_min(1).float()).sum() / max(1, G), sum(greedy) / len(greedy)
        return risk.mean(), sum(greedy) / len(greedy)

    def acoustic_support(self, lp, n50, text):
        """How well the CTC posteriors lp [T,V] of a recording support each character of `text` (letters and digits only, in order):
        forced alignment of the acoustic tokens of ctc_text(text), mean posterior of each token's span -> one value in [0, 1] per character.
        Text that cannot be aligned at all (more tokens than frames) is unsupported: zeros."""
        import torchaudio
        if self._actok is None:
            from tokenizers import Tokenizer
            self._actok = Tokenizer.from_file(str(Path(__file__).resolve().parents[3] / 'artifacts/tw/acoustic_tokenizer.json'))
        n = sum(1 for ch in text if kept_char(ch)); ids = self._actok.encode(ctc_text(text)).ids
        if not ids or not n: return [0.] * n
        try:
            al, sc = torchaudio.functional.forced_align(lp[None, :n50], torch.tensor([ids], device=lp.device, dtype=torch.int32), blank=0)
            spans = torchaudio.functional.merge_tokens(al[0], sc[0].exp(), blank=0)
        except Exception: return [0.] * n
        if len(spans) != len(ids): return [0.] * n
        per = []
        for i, sp in zip(ids, spans): per += [float(sp.score)] * sum(1 for ch in self._actok.decode([i]) if kept_char(ch))
        return per if len(per) == n else [sum(per) / max(1, len(per))] * n

    def token_credit(self, out, rows, hyps, owner, texts, instructions, seq_rewards, mode):
        """RL with a reward PER WRITTEN TOKEN instead of one per answer (2026-11-25).  The published RL stages for ASR give every token of an
        answer the same reward (the answer's error rate); here the reward says which tokens are to blame, and the CTC head says whether a
        wrong token had acoustic support.
          tok      (transcript used)   characters of the answer aligned to the transcript: +1 right, -1 substituted / inserted / standing
                                       where something was left out, -2 when wrong AND the CTC posteriors do not support it (invented)
          reffree  (no transcript)     2 x acoustic support - 1 per character; the end token is rewarded for a length close to the CTC reading
        A token's reward is the lowest (tok) / mean (reffree) of its characters; punctuation and spaces are neutral.  Advantage = (reward -
        mean) / std over all tokens of the answers of one recording; loss = sum advantage x negative log-probability / tokens."""
        from rapidfuzz.distance import Levenshtein
        tok = self.ice.tokenizer; dev = out['h12'].device; uniq = sorted(set(rows))
        with torch.no_grad(): lps = {i: self.heads.ctc(out['h50'][i:i + 1]).float().log_softmax(-1)[0] for i in uniq}
        tr, key = [], []   # per answer: reward per target token (None = neutral), last = the end token
        chars = []         # per answer: (token offsets, character index, character rewards, transcript position of each character, end reward)
        for k, (i, h) in enumerate(zip(rows, hyps)):
            enc = tok(h, add_special_tokens=False, return_offsets_mapping=True); offs = enc['offset_mapping']
            flags = [kept_char(ch) for ch in h]; hc = ''.join(ch for ch, f in zip(h, flags) if f); n50 = int(out['n50'][i])
            # mwer_acoustic=false (ablation, 2026-11-25): no acoustic support, so a wrong character is -1 whatever the CTC posteriors say
            sup = self.acoustic_support(lps[i], n50, h) if (mode == 'reffree' or self.weights.get('mwer_acoustic', True)) else [1.] * sum(flags); pos = 0; index = []
            for f in flags: index.append(pos if f else -1); pos += int(f)
            rkey = [None] * len(hc)
            if mode == 'tok':
                rc = ''.join(ch for ch in texts[i] if kept_char(ch)); cr = [1.] * len(hc); end = 1.
                ops = Levenshtein.opcodes(rc, hc); ops = ops.as_list() if hasattr(ops, 'as_list') else [tuple(o) for o in ops]
                for op, a0, a1, b0, b1 in ops:
                    if op in ('replace', 'insert'):
                        for j in range(b0, b1): cr[j] = -1.
                    elif op == 'delete':
                        if b0 < len(cr): cr[b0] = -1.
                        else: end = -1.
                    if op in ('equal', 'replace'):
                        for j in range(b0, b1): rkey[j] = ('r', a0 + min(j - b0, max(0, a1 - a0 - 1)))
                    elif op == 'insert':
                        for j in range(b0, b1): rkey[j] = ('i', a0)
                cr = [-2. if c < 0 and sup[j] < 0.5 else c for j, c in enumerate(cr)]
                if seq_rewards[k] < 0: end = -2.
            else:
                cr = [2 * x - 1 for x in sup]; a = lps[i][:n50].argmax(-1); a = a[torch.cat([a.new_ones(1, dtype=torch.bool), a[1:] != a[:-1]])]; a = a[a != 0].tolist()
                Lc = sum(1 for ch in self._actok.decode(a) if kept_char(ch)); end = 1 - 2 * min(1., abs(len(hc) - Lc) / max(1, Lc))
                if len(hc) > 2 * Lc + 4: end = -2.
            one = []
            for a0, a1 in offs:
                cs = [cr[index[j]] for j in range(a0, min(a1, len(index))) if index[j] >= 0]
                one.append(None if not cs else (min(cs) if mode == 'tok' else sum(cs) / len(cs)))
            tr.append(one + [end]); chars.append((offs, index, cr, rkey, end))
        r = torch.tensor(rows, device=dev); o = {'h12': out['h12'][r], 'n12': out['n12'][r]}
        nll, own_tok = self.lm_loss(o, hyps, [instructions[i] if instructions else ASR_INSTRUCTION for i in rows], per_row='tokens')
        # normalisation (2026-11-25, after the first ablation): 'token' = mean over every scored token of every answer of the batch (C of the
        # first ablation); 'answer' = per answer the mean over its tokens, summed over the answers of a recording, mean over recordings,
        # i.e. the scale of the GRPO loss above (about N times larger than 'token').  Default 'answer' for reffree (no run used the other).
        norm = self.weights.get('mwer_norm', 'answer' if mode == 'reffree' else 'token')
        if mode == 'tok' and self.weights.get('mwer_baseline') == 'position':
            # C3 (2026-11-25, after the analysis of the 16-GPU run: at this stage the update is almost pure noise -- the gradient norm falls
            # as 1/sqrt(GPUs) -- so the RL signal must not be diluted).  Baseline per POSITION of the transcript instead of per recording:
            # a character aligned to transcript character j is compared with the mean reward of what the answers of the same recording wrote
            # at j (inserted characters: the answers that inserted nothing there count as +1).  Positions where all answers agree give exactly
            # zero, so the gradient comes only from the contested decisions.  Token advantage = its most negative character if one is negative,
            # else its largest; the end token is compared with the mean end reward.  Loss = SUM over tokens (a contested decision weighs the
            # same in a short and a long answer) with mwer_norm=sum, else (default here) the per-answer mean as in GRPO; summed over the
            # answers of a recording, mean over recordings.
            from collections import defaultdict
            G = max(owner) + 1; groups = [[k for k in range(len(rows)) if owner[k] == g] for g in range(G)]
            loss = nll.sum() * 0; live = 0; nz = 0; tot = 0
            for g, ks in enumerate(groups):
                acc = defaultdict(list); has_ins = defaultdict(set)
                for k in ks:
                    for c, kk in zip(chars[k][2], chars[k][3]):
                        if kk is None: continue
                        acc[kk].append(c)
                        if kk[0] == 'i': has_ins[kk].add(k)
                base = {}
                for kk, v in acc.items():
                    if kk[0] == 'i': v = v + [1.] * (len(ks) - len(has_ins[kk]))
                    base[kk] = sum(v) / len(v)
                ends = [chars[k][4] for k in ks]; be = sum(ends) / len(ends)
                allr = [c for k in ks for c in chars[k][2]] + ends; mu = sum(allr) / len(allr); sd = (sum((x - mu) ** 2 for x in allr) / len(allr)) ** .5
                if sd <= 1e-4: continue
                live += 1
                for k in ks:
                    offs, index, cr, rk, end = chars[k]
                    ca = [0. if kk is None else (c - base[kk]) / (sd + 1e-4) for c, kk in zip(cr, rk)]
                    one = []
                    for a0, a1 in offs:
                        cs = [ca[index[j]] for j in range(a0, min(a1, len(index))) if index[j] >= 0]
                        one.append(0. if not cs else (min(cs) if min(cs) < 0 else max(cs)))
                    one.append((end - be) / (sd + 1e-4)); mine = nll[own_tok == k]
                    if len(mine) != len(one): continue
                    adv = torch.tensor(one, device=dev); loss = loss + (adv * mine.float()).sum() / (1 if norm == 'sum' else len(one))   # 'sum' made the RL gradient 100x GRPO's (test: norm 460)
                    nz += int((adv.abs() > 1e-6).sum()); tot += len(one)
            self.mwer_live = live / max(1, G); self.mwer_tokfrac = nz / max(1, tot)
            return loss / max(1, G)
        G = max(owner) + 1; loss = nll.sum() * 0; live = 0; count = 0
        vals = [[] for _ in range(G)]
        for k, one in enumerate(tr): vals[owner[k]] += [x for x in one if x is not None]
        stat = [(sum(v) / len(v), (sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v)) ** 0.5) if v else (0., 0.) for v in vals]
        live = sum(1 for m, sd in stat if sd > 1e-4) / max(1, G)
        for k, one in enumerate(tr):
            mine = nll[own_tok == k]; m, sd = stat[owner[k]]
            if len(mine) != len(one) or sd <= 1e-4: continue
            adv = torch.tensor([0. if x is None else (x - m) / (sd + 1e-4) for x in one], device=dev)
            k_n = sum(1 for x in one if x is not None)
            loss = loss + ((adv * mine.float()).sum() / max(1, k_n) if norm == 'answer' else (adv * mine.float()).sum()); count += k_n
        self.mwer_live = live
        return loss / max(1, G) if norm == 'answer' else loss / max(1, count)

    def forward(self, wave, n_src, tokens, token_len, source_rate=16000, texts=None, tasks=None, instructions=None, pair=None):
        device = self.heads.ctc.weight.device; tokens = tokens.to(device); token_len = token_len.to(device); w = self.weights
        # round 12 (2026-11-25).  specaug: share of the rows whose log-Mel gets frequency and time masks (spec_augment); pair: row of the
        # original for rows that are its degraded copy (twdata.pair_rows).  The original of a pair is never masked: it is the target.
        spec = None; pair = pair.to(device) if pair is not None and self.training and bool((pair >= 0).any()) else None
        if self.training and w.get('specaug'):
            spec = torch.rand(wave.shape[0], device=device) < float(w['specaug'])
            if pair is not None: spec[pair[pair >= 0]] = False
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            out = self.encode(wave, n_src, source_rate, tasks, spec)
            ctc, _ = ctc_per_utterance(self.heads.ctc(out['h50']), out['n50'], tokens, token_len)
            anchor, _ = ctc_per_utterance(self.heads.anchor_ctc(out['anchor']), out['n50'], tokens, token_len)
            zero = ctc.detach() * 0; c25 = c12 = ar = zero; ok25 = ok12 = None; n_ar = 0
            if w.get('ctc25', 0): c25, ok25 = ctc_per_utterance(self.aux['ctc25'](out['h25']), out['n25'], tokens, token_len)
            if w.get('ctc12', 0): c12, ok12 = ctc_per_utterance(self.aux['ctc12'](out['h12']), out['n12'], tokens, token_len)
            n_stream = 0; pros = spk = zero
            if self.stage != 's1':
                if self.stream_p and self.training and texts is not None:
                    out_lm, texts_lm, ins_lm, n_stream = self.stream_rows(out, tokens, token_len, texts, tasks, instructions)
                else: out_lm, texts_lm, ins_lm = out, texts, instructions
                ar, n_ar = self.lm_loss(out_lm, texts_lm, ins_lm)
            if 'prosody' in self.aux: pros = self.prosody_loss(out, wave.to(device), n_src.to(device))
            if 'spk' in self.aux and self.training: spk = self.speaker_loss(out)
            cons = feat = mw = zero; mw_err = 0.
            if pair is not None and (w.get('consist') or w.get('consist_feat')): cons, feat = self.consistency_loss(out, pair)
            if self.training and w.get('mwer') and self.stage != 's1' and texts is not None: mw, mw_err = self.mwer_loss(out, texts, tasks, instructions, pair, tokens, token_len)
        loss = w.get('ar', 0) * ar + w['ctc'] * ctc + w['anchor'] * anchor + w.get('ctc25', 0) * c25 + w.get('ctc12', 0) * c12 + w.get('prosody', 0) * pros + w.get('speaker', 0) * spk \
            + w.get('consist', 0) * cons + w.get('consist_feat', 0) * feat + w.get('mwer', 0) * mw
        stats = torch.stack([loss.detach().float(), ctc.detach().float(), anchor.detach().float(), c25.detach().float(), c12.detach().float(), ar.detach().float(),
                             zero + (float(ok25.sum()) if ok25 is not None else 0.), zero + (float(ok12.sum()) if ok12 is not None else 0.), zero + float(n_ar),
                             pros.detach().float(), spk.detach().float(), zero + float(n_stream), cons.detach().float(), feat.detach().float(), mw.detach().float(), zero + float(mw_err), zero + float(getattr(self, 'mwer_live', 0.)), zero + float(getattr(self, 'mwer_tokfrac', 0.))])
        return loss, stats

STAT_NAMES = ['loss', 'ctc', 'anchor', 'ctc25', 'ctc12', 'ar', 'n_ctc25', 'n_ctc12', 'ar_tokens', 'prosody', 'speaker', 'stream_rows', 'consist', 'consist_feat', 'mwer', 'mwer_err', 'mwer_live', 'mwer_tokfrac']
def kept_char(ch):
    """Is this character of a written answer part of what was said (a letter, digit or mark after NFKC), as opposed to punctuation / space?"""
    import unicodedata
    return any(unicodedata.category(c)[0] in 'LNM' for c in unicodedata.normalize('NFKC', ch))


def asr_reward(ref, hyp, cer):
    """Reward of one written answer for the GRPO stage (2026-11-25, after the rule-based rewards of Gao et al. 2025, NIM4-ASR and the
    Qwen-Audio ASR report): 1 - error rate (edit distance / reference length on ctc_text, clipped to [0, 1]); when the transcript has
    Latin-script words (code-switching, names), 30 % of the reward is the mean of their recall and precision instead; and -1 for an
    invented answer: more than twice as long as the transcript, a loop, or （沒有語音） although somebody speaks."""
    import re
    a, b = ctc_text(ref), ctc_text(hyp)
    if len(b) > 2 * len(a) + 4 or '沒有語音' in hyp or re.search(r'(.{2,12}?)\1{3,}', b): return -1.
    r = 1 - min(1., cer); kw = re.findall(r'[a-z]+', ref.lower())
    if kw:
        got = re.findall(r'[a-z]+', hyp.lower()); hit = sum(1 for x in kw if x in got); r = 0.7 * r + 0.3 * 0.5 * (hit / len(kw) + (sum(1 for x in got if x in kw) / len(got) if got else 0.))
    return r


def spec_augment(mel, n_frames, rows, freq_masks=2, freq_width=0.12, time_masks=5, time_width=0.04):
    """SpecAugment (Park et al. 2019) on the normalised log-Mel [B,T,M] of the rows where `rows` is set: 2 frequency masks of up to 12 % of
    the bands, 5 time masks of up to 4 % of the recording each (about 10 % of the frames on average; adaptive as in Conformer training).
    Masked cells get 0 = the mean of their frame after the per-frame normalisation of the frontend."""
    mel = mel.clone(); M = mel.shape[2]
    for i in torch.nonzero(rows)[:, 0].tolist():
        T = int(n_frames[i])
        for _ in range(freq_masks):
            f = int(torch.randint(0, int(M * freq_width) + 1, (1,))); a = int(torch.randint(0, M - f + 1, (1,))); mel[i, :, a:a + f] = 0
        for _ in range(time_masks):
            t = int(torch.randint(0, max(1, int(T * time_width)) + 1, (1,))); a = int(torch.randint(0, max(1, T - t + 1), (1,))); mel[i, a:a + t] = 0
    return mel


STREAM_INSTRUCTIONS = ['（即時字幕）請寫出到目前為止聽到的內容。', '（串流轉寫）音訊還沒結束，請寫出目前已經說出的部分。', '（即時字幕）到這裡為止說了什麼？']


def frame_prosody(wave, n_src, n12):
    """int16 16 kHz [B,S] -> per 80 ms frame (the 12.5 Hz grid of h12): log F0, voiced, log energy, valid  (each [B,T]).
    F0 = the strongest normalised autocorrelation peak between 60 and 500 Hz (lag-unbiased); voiced when that peak exceeds 0.5."""
    B, T, hop = wave.shape[0], int(n12.max()), 1280
    x = wave.float() / 32768; need = T * hop
    if x.shape[1] < need: x = F.pad(x, (0, need - x.shape[1]))
    fr = x[:, :need].reshape(B, T, hop); fr = fr - fr.mean(-1, keepdim=True); e = (fr ** 2).mean(-1)
    ac = torch.fft.irfft(torch.fft.rfft(fr, 2048).abs() ** 2, 2048)[..., :268]
    ac = ac / (hop - torch.arange(268, device=wave.device)).float() * hop
    r = ac[..., 32:268] / ac[..., :1].clamp_min(1e-9); peak, lag = r.max(-1); lag = (lag + 32).float()
    valid = torch.arange(T, device=wave.device)[None] < torch.minimum(n12, n_src // hop)[:, None]
    return torch.log(16000. / lag), (peak > 0.5) & (e > 1e-6), torch.log(e + 1e-8), valid


def trainable_names(core, device='cpu'):
    """Parameters that actually receive a gradient for this stage / conditioning mode (the others stay at their initial value and
    are excluded from the optimizer and from DDP's bookkeeping).  Determined by one synthetic backward, identical on every rank."""
    g = torch.Generator().manual_seed(0); was = core.training; core.train()
    wave = (torch.randn(2, 16000 * 3, generator=g) * 3000).to(torch.int16); n = torch.tensor([48000, 40000])
    tokens = torch.tensor([[5, 6], [7, 0]]); tl = torch.tensor([2, 1])
    for p in core.parameters(): p.grad = None
    loss, _ = core(wave, n, tokens, tl, 16000, texts=['測試', '好'] if core.stage != 's1' else None, tasks=['asr_zh', 'lyrics_nan']); loss.backward()
    names = [n for n, p in core.named_parameters() if p.grad is not None]
    for p in core.parameters(): p.grad = None
    core.train(was); return names


def rank_scales(norms, ratio):
    """norms [ranks, groups]: gradient norm of every parameter group on every rank.  Returns (scale [ranks, groups], ok [ranks]).
    A rank whose group norm exceeds `ratio` x the median of the ranks is scaled down to that bound; a rank with a non-finite
    norm is left out (ok False).  Scale-free and stateless: the bound follows the gradients of the step itself."""
    ok = torch.isfinite(norms).all(1); live = norms[ok]
    if not len(live): return torch.zeros_like(norms), ok
    bound = ratio * live.median(0).values
    scale = torch.where(norms > bound[None], bound[None] / norms.clamp_min(1e-30), torch.ones_like(norms))
    return torch.where(ok[:, None], scale, torch.zeros_like(scale)), ok


def reduce_rank_gradients(groups, ratio, distributed, bucket=1 << 27):
    """Robust replacement of DistributedDataParallel's plain mean of the ranks' gradients (2026-11-20).

    In S2 single batches gave a gradient 20 - 400 times the usual size (one time position of one recording, amplified inside the
    encoder); averaged over 24 ranks it still was most of the step, global clipping then rescaled the whole update onto it, and
    the AR loss and the generated text degraded from step 4,000 on.  Here every rank first bounds each parameter group of ITS OWN
    gradient to `ratio` x the median norm of that group over the ranks of this step, then the ranks are averaged.  Ordinary steps
    are unchanged (no rank is above the bound).  groups: list of parameter lists (the optimiser groups).
    Returns {'worst': largest norm / median over ranks and groups, 'clipped': rank-groups scaled down, 'nonfinite': ranks left out}."""
    import torch.distributed as dist
    for g in groups:
        for p in g:
            if p.grad is None: p.grad = torch.zeros_like(p)
    local = torch.stack([torch.sqrt(sum((p.grad.float() ** 2).sum() for p in g)) for g in groups])
    if distributed:
        every = [torch.zeros_like(local) for _ in range(dist.get_world_size())]; dist.all_gather(every, local); norms = torch.stack(every); me = dist.get_rank()
    else: norms = local[None]; me = 0
    scale, ok = rank_scales(norms, ratio); n_ok = max(1, int(ok.sum()))
    for g, s in zip(groups, scale[me]):
        for p in g:
            if bool(ok[me]): p.grad.mul_(s.to(p.grad.dtype))
            else: p.grad.zero_()   # also clears NaN / inf
    if distributed:
        params = [p for g in groups for p in g]; cur = []; size = 0
        def flush():
            flat = torch.cat([p.grad.reshape(-1).float() for p in cur]); dist.all_reduce(flat); flat /= n_ok; at = 0
            for p in cur: n = p.numel(); p.grad.copy_(flat[at:at + n].view_as(p.grad)); at += n
        for p in params:
            cur.append(p); size += p.numel()
            if size >= bucket: flush(); cur = []; size = 0
        if cur: flush()
    live = norms[ok]; med = live.median(0).values.clamp_min(1e-30) if len(live) else norms.new_ones(norms.shape[1])
    # local_sq: mean over the ranks of the squared norm of a rank's own gradient (before averaging) -> with the squared norm of the averaged
    # gradient it gives the gradient noise scale (McCandlish et al. 2018), see scripts/noise_scale.py
    return {'worst': float((live / med[None]).max()) if len(live) else float('nan'), 'clipped': int(((scale < 1) & ok[:, None]).sum()), 'nonfinite': int((~ok).sum()),
            'local_sq': float(((norms * scale)[ok] ** 2).sum(1).mean()) if len(live) else float('nan')}   # after the rank bound: what is averaged


def lr_at(step, total, warmup_ratio, min_ratio):
    warm = max(1, int(total * warmup_ratio))
    if step < warm: return (step + 1) / warm
    return min_ratio + (1 - min_ratio) * .5 * (1 + math.cos(math.pi * min(1., (step - warm) / max(1, total - warm))))


def cer_counts(ref, hyp):
    try:
        from rapidfuzz.distance import Levenshtein; return Levenshtein.distance(ref, hyp), len(ref)
    except ImportError:
        from ..evaluation.metrics import distance; return distance(ref, hyp), len(ref)


@torch.no_grad()
def evaluate(core, acoustic_tok, rows, max_seconds=400., heads=('h50', 'anchor', 'h25', 'h12')):
    """Fixed held-out rows (twdata.read_heldout), per source: greedy-CTC character error rate of every head against
    ctc_text(reference); in stage S2 also the AR negative log-likelihood per target token through Barbet."""
    was = core.training; core.eval(); device = core.heads.ctc.weight.device
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]['wave'])); preds = {}; nll = {}; batch = []
    def flush():
        n = torch.tensor([len(rows[i]['wave']) for i in batch]); wave = torch.zeros(len(batch), int(n.max()), dtype=torch.int16)
        for b, i in enumerate(batch): wave[b, :n[b]] = torch.from_numpy(rows[i]['wave'])
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            out = core.encode(wave, n, 16000, [rows[i]['task'] for i in batch])
            logits = {'h50': (core.heads.ctc(out['h50']), out['n50']), 'anchor': (core.heads.anchor_ctc(out['anchor']), out['n50']),
                      'h25': (core.aux['ctc25'](out['h25']), out['n25']), 'h12': (core.aux['ctc12'](out['h12']), out['n12'])}
            if core.stage != 's1':
                total, count = core.lm_loss(out, [rows[i]['text'] for i in batch], [rows[i]['instruction'] for i in batch], per_row=True)
                for b, i in enumerate(batch): nll[i] = (float(total[b]), int(count[b]))
        for h in heads:
            lg, ln = logits[h]; best = lg.float().argmax(-1).cpu()
            for b, i in enumerate(batch):
                # collapse repeats, drop blanks.  (AcousticTokenizer.greedy takes LOGITS and applies argmax itself: giving it these ids
                # decoded one junk token per utterance, so every dev CER written before 2026-11-18 20:10 was ~100 % whatever the model.)
                ids = torch.unique_consecutive(best[b, :int(ln[b])]).tolist(); preds.setdefault(i, {})[h] = acoustic_tok.decode([t for t in ids if t != 0])
    for i in order:
        if batch and (len(batch) + 1) * len(rows[i]['wave']) / 16000 > max_seconds: flush(); batch = []
        batch.append(i)
    if batch: flush()
    result = {}; records = []
    for name in sorted({r['source'] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r['source'] == name]; res = {'utterances': len(idx), 'hours': sum(rows[i]['duration'] for i in idx) / 3600}
        if rows[idx[0]]['kind'] != 'music_qa':
            for h in heads:
                e = c = 0
                for i in idx:
                    d, n = cer_counts(ctc_text(rows[i]['text']), preds[i][h]); e += d; c += n
                res[h] = {'cer': e / max(1, c), 'errors': e, 'characters': c}
        if nll: res['ar_nll_per_token'] = sum(nll[i][0] for i in idx) / max(1, sum(nll[i][1] for i in idx)); res['ar_tokens'] = sum(nll[i][1] for i in idx)
        result[name] = res
    for i, r in enumerate(rows):
        rec = {'source': r['source'], 'record_id': r['record_id'], 'group': r['group'], 'task': r['task']}
        if r['kind'] != 'music_qa': rec.update(reference=ctc_text(r['text']), **{f'hyp_{h}': preds[i][h] for h in heads})
        if i in nll: rec['ar_nll_per_token'] = nll[i][0] / max(1, nll[i][1])
        records.append(rec)
    core.train(was)
    return result, records


def lm_state(core):
    """all weights of the fine-tuned Barbet (FP32 masters); the tied output head is the embedding and is stored once"""
    return {n: p.detach().cpu() for n, p in core.ice.barbet.state_dict().items() if n != 'lm_head.weight'} if core.lm_mode == 'full' else {}


def load_lm(core, state):
    lm = core.ice.barbet; missing, unexpected = lm.load_state_dict(state, strict=False)
    if unexpected or set(missing) - {'lm_head.weight'}: raise ValueError(f'LM weights of the checkpoint do not fit: missing {missing}, unexpected {unexpected}')
    lm.lm_head.weight = lm.model.embed_tokens.weight


def lora_state(core): return {n: p.detach().cpu() for n, p in zip(core.lora_names, getattr(core, 'lora', []))}


def load_lora(core, state):
    if set(state) != set(core.lora_names): raise ValueError('LoRA parameters of the checkpoint do not match the installed targets')
    with torch.no_grad():
        for n, p in zip(core.lora_names, core.lora): p.copy_(state[n])


@torch.no_grad()
def calibrate_bridge(core, rows):
    """bridge.AudioBridge.calibrate on held-out rows: the scale that gives the audio embeddings the RMS of Barbet's text embeddings."""
    was = core.training; core.eval(); device = core.heads.ctc.weight.device; tok = core.ice.tokenizer
    n = torch.tensor([len(r['wave']) for r in rows]); wave = torch.zeros(len(rows), int(n.max()), dtype=torch.int16)
    for b, r in enumerate(rows): wave[b, :n[b]] = torch.from_numpy(r['wave'])
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        out = core.encode(wave, n, 16000, [r['task'] for r in rows])
    feats = torch.cat([out['h12'][b, :int(out['n12'][b])] for b in range(len(rows))]).float()
    ids = torch.tensor([i for r in rows for i in tok.encode(r['text'], add_special_tokens=False)], device=core.ice.barbet.model.embed_tokens.weight.device)
    report = core.bridge.calibrate(feats[None], core.ice.barbet.model.embed_tokens(ids)[None]); core.train(was)
    return report


@torch.no_grad()
def loops(ids, longest=64):
    """Does ids end in one stretch of tokens repeated without a break far more often than speech or a song does (one token 16 times,
    a stretch of 2 - 3 tokens 8 times, a longer one up to `longest` tokens 5 times)?  -> (length of the stretch, repeats) or None."""
    n = len(ids)
    for p in range(1, min(longest, n // 5) + 1):
        k = 16 if p == 1 else 8 if p <= 3 else 5
        if n >= k * p and all(ids[n - 1 - j] == ids[n - 1 - j - p] for j in range((k - 1) * p)): return p, k
    return None


def generate(core, rows, max_new_tokens=160, loop_guard=False):
    """What the model actually writes through Barbet (greedy), one recording at a time: [(generated text, hit the token limit)].
    loop_guard: greedy decoding repeats one phrase up to the token limit on a few recordings and does not come back from it (forbidding
    the repeated token only makes it alternate between two phrases: tried 2026-11-21).  With the guard the text ends where the loop is
    recognised (see loops()) and the phrase is kept once.  Off in the evaluation during training so that dev numbers stay comparable."""
    was = core.training; core.eval(); lm, tok = core.ice.barbet, core.ice.tokenizer; lm_was = lm.training; lm.eval()
    device = core.heads.ctc.weight.device; emb = lm.model.embed_tokens; out_text = []
    for r in rows:
        wave = torch.from_numpy(r['wave'])[None]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            out = core.encode(wave, torch.tensor([wave.shape[1]]), 16000, [r['task']])
            audio = core.bridge.layers(out['h12'][:, :int(out['n12'][0])]) * core.bridge.scale
            pre = emb(torch.tensor([core.prefix(r['instruction'])], device=emb.weight.device)); suf = emb(torch.tensor([core.suffix], device=emb.weight.device))
            values = torch.cat([pre, audio.to(pre.dtype), suf], 1); cache = None; ids = []
            for _ in range(max_new_tokens):
                res = lm.model(inputs_embeds=values, past_key_values=cache, use_cache=True, return_dict=True)
                logits = lm.lm_head(res.last_hidden_state[:, -1]).float(); logits[:, len(tok):] = -torch.inf
                t = int(logits.argmax(-1)); cache = res.past_key_values
                if t == tok.eos_token_id: break
                ids.append(t); values = emb(torch.tensor([[t]], device=emb.weight.device))
                loop = loops(ids) if loop_guard else None
                if loop: ids = ids[:len(ids) - loop[0] * (loop[1] - 1)]; break
        out_text.append((tok.decode(ids, skip_special_tokens=True), len(ids) == max_new_tokens))
    lm.train(lm_was); core.train(was)
    return out_text


def score_generation(rows, generated):
    """per source: CER of the generated text for transcription-type rows (both sides through ctc_text), share of runs that hit the token limit"""
    res = {}
    for name in sorted({r['source'] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r['source'] == name]; e = c = 0
        for i in idx:
            if rows[i]['kind'] != 'music_qa':
                d, n = cer_counts(ctc_text(rows[i]['text']), ctc_text(generated[i][0])); e += d; c += n
        res[name] = {'generated': len(idx), 'hit_token_limit': sum(generated[i][1] for i in idx) / len(idx)}
        if c: res[name]['generated_cer'] = e / c
    return res


def atomic_save(obj, path):
    path = Path(path)
    if path.exists(): raise FileExistsError('checkpoint overwrite refused')
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f: torch.save(obj, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path); return path
