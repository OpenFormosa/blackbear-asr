#!/usr/bin/env python3
"""Fine-tune BlackBear-ASR on your own recordings (one GPU; the same losses as the last training stage).

    python scripts/finetune.py --model OpenFormosa/blackbear-asr --train train.jsonl --dev dev.jsonl --out my-blackbear-asr

Manifest: one JSON object per line
    {"audio": "clips/0001.wav", "text": "今天天氣很好。", "language": "zh"}
    {"audio": "clips/0002.wav", "text": "...", "language": "nan", "instruction": "請將這段臺語語音寫成文字。"}     # instruction optional
language: zh | nan | auto | hak | en | ja.  Audio of any sample rate (resampled to 16 kHz); 1 to 30 seconds per clip works best.
Relative audio paths are read relative to the manifest.

Loss = AR cross-entropy of the answer through Barbet + 0.3 CTC + 0.1 anchor CTC on the acoustic encoder (twtrain.Core).
What is trained (--train-part):
    all      encoder, bridge, heads and every Barbet weight (as in the release training; 27.6 GB peak on short clips)
    acoustic encoder, bridge and heads only; Barbet frozen (14.8 GB peak, 11.0 GB with --max-batch-seconds 60; best for a new
             accent / microphone / noise)
    lora     every weight frozen; small LoRA adapters on the linear layers of --lora-targets are trained instead.  The output folder
             then holds only the adapter (lora.safetensors, lora_config.json); from_pretrained(out) loads the base model and adds it.
             scripts/merge_lora.py turns it into a full release folder
Prepare the manifests with scripts/prepare_manifest.py and compare before / after with scripts/evaluate.py (docs/tutorials/05-finetune.md).
The development set is scored before training and every --eval-every steps; the output folder is written only when the score improves.
The output folder has the release layout, so BlackBearASR.from_pretrained(out) loads it.

For long runs (many hours of audio):
    --check-pairs N   before training, transcribe N random training clips with the starting model and stop when most of them
                      share almost nothing with their transcript (rows shifted against the audio, wrong files)
    --workers N       read and resample the audio in N processes; --wave-cache DIR keeps the decoded audio for the next run
    --save-every N    also keep the latest state in OUT/last (release layout + step.json); --resume continues from it
    A batch that runs out of GPU memory is split in halves (gradients are summed, so the step is the same); a batch that still
    fails is skipped, and training stops when more than --max-skip-rate of the last 500 batches were skipped.
"""
import argparse, collections, gc, json, math, random, shutil, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / 'src'))
from blackbear_ice.api import BlackBearASR, LANGUAGE_TASK, TRANSCRIBE, load_audio   # noqa: E402
from blackbear_ice.training.lora import CONFIG, TARGETS, add_lora, load_lora_weights, read_config, save_lora   # noqa: E402


def read_manifest(path):
    rows = []; base = Path(path).resolve().parent
    for i, line in enumerate(open(path, encoding='utf-8'), 1):
        if not line.strip(): continue
        r = json.loads(line); lang = r.get('language', 'zh')
        if lang not in LANGUAGE_TASK: raise SystemExit(f'{path}:{i}: language must be one of {sorted(LANGUAGE_TASK)}')
        p = Path(r['audio']); p = p if p.is_absolute() else base / p
        rows.append(dict(audio=str(p), text=r['text'], task=LANGUAGE_TASK[lang], instruction=r.get('instruction') or TRANSCRIBE[LANGUAGE_TASK[lang]]))
    return rows


def read_waves(paths, workers=1, cache=None):
    """16 kHz int16 audio for every path, decoded in `workers` processes; `cache` keeps them in one .npy for the next run"""
    import numpy as np
    cache = Path(cache) if cache else None
    if cache and (cache / 'index.json').exists() and json.loads((cache / 'index.json').read_text(encoding='utf-8')) == paths:
        flat = np.load(cache / 'waves.npy', mmap_mode='r'); off = np.load(cache / 'offsets.npy')
        print(f'audio read from {cache}', flush=True); return [np.array(flat[off[i]:off[i + 1]]) for i in range(len(paths))]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex: waves = list(ex.map(load_audio, paths, chunksize=64))
    else: waves = [load_audio(p) for p in paths]
    if cache:
        cache.mkdir(parents=True, exist_ok=True); np.save(cache / 'waves.npy', np.concatenate(waves) if waves else np.zeros(0, np.int16))
        np.save(cache / 'offsets.npy', np.cumsum([0] + [len(w) for w in waves])); (cache / 'index.json').write_text(json.dumps(paths), encoding='utf-8')
    return waves


def batches(rows, waves, max_seconds, rng):
    order = sorted(range(len(rows)), key=lambda i: len(waves[i])); out = []; cur = []; longest = 0
    for i in order:
        n = len(waves[i])
        if cur and (len(cur) + 1) * max(longest, n) > max_seconds * 16000: out.append(cur); cur = []; longest = 0
        cur.append(i); longest = max(longest, n)
    if cur: out.append(cur)
    rng.shuffle(out); return out


def collate(idx, rows, waves, ids):
    n = torch.tensor([len(waves[i]) for i in idx]); wave = torch.zeros(len(idx), int(n.max()), dtype=torch.int16)
    tl = torch.tensor([len(ids[i]) for i in idx]); tok = torch.zeros(len(idx), max(1, int(tl.max())), dtype=torch.long)
    for k, i in enumerate(idx):
        wave[k, :len(waves[i])] = torch.from_numpy(waves[i]); tok[k, :len(ids[i])] = torch.tensor(ids[i])
    return dict(wave=wave, n_src=n, tokens=tok, token_len=tl, texts=[rows[i]['text'] for i in idx],
                tasks=[rows[i]['task'] for i in idx], instructions=[rows[i]['instruction'] for i in idx])


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or 'out of memory' in str(e)


def backward(core, b, rows, waves, ids):
    """loss.backward() for batch b.  On out-of-memory the batch is split in halves and the gradients are summed, each half
    weighted by its share of the clips.  Returns (stats, number of splits, reason); stats is None when the batch was skipped."""
    pending = [b]; stats = None; splits = 0
    while pending:
        sub = pending.pop(0); oom = False
        try:
            x = collate(sub, rows, waves, ids)
            loss, stats = core(x['wave'], x['n_src'], x['tokens'], x['token_len'], 16000, x['texts'], x['tasks'], x['instructions'])
            (loss * (len(sub) / len(b))).backward(); del loss, x
        except (RuntimeError, ValueError) as e:
            if not is_oom(e): return None, splits, f'{type(e).__name__}: {str(e)[:120]}'
            oom = True
        if oom:            # freed outside the except block, whose traceback still holds the activations
            loss = x = stats = None; gc.collect(); torch.cuda.empty_cache()
            if len(sub) == 1: return None, splits, f'out of memory on one {len(waves[sub[0]]) / 16000:.1f} s clip'
            pending = [sub[:len(sub) // 2], sub[len(sub) // 2:]] + pending; splits += 1
    return stats, splits, ''


def check_pairs(asr, rows, waves, n, seed):
    """transcribe n random training clips with the starting model and stop when most of them share almost nothing with their
    transcript.  That is what rows shifted against the audio look like, and a run on such data learns to ignore the audio."""
    from blackbear_ice.evaluation.scoring import edit_distance
    from blackbear_ice.training.text import ctc_text
    inv = {v: k for k, v in LANGUAGE_TASK.items()}; bad = []
    pick = random.Random(seed).sample(range(len(rows)), min(n, len(rows)))
    asr.core.eval(); asr.core.ice.barbet.eval()
    for i in pick:
        r = rows[i]; hyp = asr.transcribe(waves[i], sample_rate=16000, language=inv[r['task']], instruction=r['instruction'])
        ref, h = ctc_text(r['text']).replace(' ', ''), ctc_text(hyp).replace(' ', '')
        if ref and edit_distance(ref, h) / len(ref) >= 0.8: bad.append((r['audio'], r['text'], hyp))
    print(f'check: {len(pick) - len(bad)} of {len(pick)} random training clips match their transcript', flush=True)
    if len(bad) * 2 > len(pick):
        for path, text, hyp in bad[:5]: print(f'  {path}\n    transcript:  {text}\n    model heard: {hyp}')
        raise SystemExit('stopped: most transcripts do not match their audio (rows shifted, wrong files?). Fix the manifest, '
                         'or pass --check-pairs 0 when the starting model cannot transcribe this language at all.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='release folder or Hugging Face repo id'); ap.add_argument('--train', required=True); ap.add_argument('--dev')
    ap.add_argument('--out', required=True); ap.add_argument('--train-part', choices=['all', 'acoustic', 'lora'], default='acoustic')
    ap.add_argument('--lora-rank', type=int, default=16, help='--train-part lora: size of the adapters'); ap.add_argument('--lora-alpha', type=float, default=32, help='the update is scaled by alpha / rank')
    ap.add_argument('--lora-dropout', type=float, default=0.05); ap.add_argument('--lr-lora', type=float, default=1e-4)
    ap.add_argument('--lora-targets', default=','.join(TARGETS), help='comma separated parts that get adapters (default: %(default)s)')
    ap.add_argument('--epochs', type=float, default=3); ap.add_argument('--max-batch-seconds', type=float, default=120)
    ap.add_argument('--lr-encoder', type=float, default=1.5e-5); ap.add_argument('--lr-new', type=float, default=5e-5); ap.add_argument('--lr-lm', type=float, default=2.5e-6)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--eval-every', type=int, default=200)
    ap.add_argument('--max-steps', type=int, help='stop after this many steps (a quick check that everything runs)')
    ap.add_argument('--max-dev', type=int, default=200, help='development clips scored at each evaluation')
    ap.add_argument('--check-pairs', type=int, default=20, help='training clips transcribed before training to catch misaligned transcripts (0: off)')
    ap.add_argument('--workers', type=int, default=1, help='processes that read and resample the training audio')
    ap.add_argument('--wave-cache', help='folder for the decoded training audio (written on the first run, read afterwards)')
    ap.add_argument('--save-every', type=int, default=0, help='keep the latest state in OUT/last every N steps (0: off)')
    ap.add_argument('--resume', action='store_true', help='continue from OUT/last (written by --save-every)')
    ap.add_argument('--max-skip-rate', type=float, default=0.05, help='stop when a larger share of the last 500 batches was skipped')
    a = ap.parse_args(); lora = a.train_part == 'lora'; targets = [t.strip() for t in a.lora_targets.split(',') if t.strip()]
    if lora and (not targets or set(targets) - set(TARGETS)): ap.error(f'--lora-targets must be chosen from {",".join(TARGETS)}')
    if lora and a.lora_rank < 1: ap.error('--lora-rank must be at least 1')
    from blackbear_ice.data.tokenizer import AcousticTokenizer
    from blackbear_ice.training.text import ctc_text
    from blackbear_ice.training.twtrain import lr_at

    out = Path(a.out); last = out / 'last'; state = {}
    if (out / ('acoustic.safetensors' if lora else CONFIG)).exists():      # from_pretrained(out) could not tell which one is meant
        raise SystemExit(f'{out} already holds {"a full model" if lora else "a LoRA adapter"}: choose another --out')
    if a.resume:
        if not (last / 'step.json').exists(): raise SystemExit(f'--resume: {last / "step.json"} not found (written by --save-every)')
        if (read_config(last) is not None) != lora: raise SystemExit(f'--resume: {last} was written with another --train-part')
        state = json.loads((last / 'step.json').read_text()); print(f'resume from {last} at step {state["step"]}', flush=True)
    torch.manual_seed(a.seed); rng = random.Random(a.seed + state.get('step', 0))
    asr = BlackBearASR.from_pretrained(str(last) if state and not lora else a.model); core = asr.core; lm = core.ice.barbet; dev = asr.device
    src = Path(a.model) if Path(a.model).exists() else None
    if src is None:
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(a.model, allow_patterns=['*.json', '*.yaml', '*.py', '*.txt', '*.model', 'LICENSE*', 'NOTICE*', 'README.md']))
    if read_config(src) is not None: raise SystemExit(f'{a.model} is a LoRA adapter: merge it first with scripts/merge_lora.py')
    actok = AcousticTokenizer.load(src / 'acoustic_tokenizer.json')

    rows = read_manifest(a.train); waves = read_waves([r['audio'] for r in rows], a.workers, a.wave_cache); ids = [actok.encode(ctc_text(r['text'])) for r in rows]
    keep = [i for i in range(len(rows)) if ids[i] and 16000 <= len(waves[i]) <= 30 * 16000]
    print(f'{len(keep)} of {len(rows)} training clips kept (1-30 s, non-empty text)'); rows = [rows[i] for i in keep]; waves = [waves[i] for i in keep]; ids = [ids[i] for i in keep]
    dev_rows = read_manifest(a.dev)[:a.max_dev] if a.dev else []
    if a.check_pairs and not state: check_pairs(asr, rows, waves, a.check_pairs, a.seed)

    # parameter groups as in training: acoustic encoder, new modules (bridge / heads / aux), Barbet; or the LoRA adapters alone
    if lora:
        adapters = add_lora(core, targets, a.lora_rank, a.lora_alpha, a.lora_dropout)
        config = dict(base_model=str(src.resolve()) if Path(a.model).exists() else a.model, base_revision=None if Path(a.model).exists() else src.name,
                      targets=targets, rank=a.lora_rank, alpha=a.lora_alpha, dropout=a.lora_dropout)
        if state:
            old = read_config(last)
            if any(old[k] != config[k] for k in ('base_model', 'base_revision', 'targets', 'rank', 'alpha')): raise SystemExit(f'--resume: {last} was trained with other LoRA options or another base model: {old}')
            load_lora_weights(adapters, last)
    else: core.requires_grad_(True); lm.requires_grad_(a.train_part == 'all')
    def keep_model(folder):
        if lora: save_lora(adapters, folder, **config)
        else: save(core, lm, src, folder, a.train_part)
    lm.gradient_checkpointing_enable({'use_reentrant': False})   # Barbet layers are recomputed in the backward pass (gradients reach the encoder through it)
    groups = {'lora': []} if lora else {'encoder': [], 'new': [], 'lm': []}
    for n, p in core.named_parameters():
        if not p.requires_grad: continue
        groups['lora' if lora else 'lm' if n.startswith('barbet.') else 'encoder' if n.startswith('encoder.') else 'new'].append(p)
    if a.train_part == 'all' and not groups['lm']: groups['lm'] = [p for p in lm.parameters() if p.requires_grad]
    lrs = {'encoder': a.lr_encoder, 'new': a.lr_new, 'lm': a.lr_lm, 'lora': a.lr_lora}
    opt = torch.optim.AdamW([dict(params=v, lr=lrs[k], name=k) for k, v in groups.items() if v], betas=(0.9, 0.98), weight_decay=0.01)
    print({k: sum(p.numel() for p in v) for k, v in groups.items()}, 'trainable parameters')

    steps_per_epoch = len(batches(rows, waves, a.max_batch_seconds, random.Random(0))); total = max(1, math.ceil(a.epochs * steps_per_epoch))
    if a.max_steps: total = min(total, a.max_steps)
    step = state.get('step', 0); best = state.get('best', math.inf); before = state.get('before', math.inf); t0 = time.time()
    if state and (out / 'dev.json').exists(): best = min(best, json.loads((out / 'dev.json').read_text())['error_rate'])   # saved after the last state
    print(f'{len(rows)} clips, {sum(map(len, waves)) / 16000 / 3600:.2f} h; {steps_per_epoch} steps per epoch, {total} steps', flush=True)
    if dev_rows and not state:
        best = before = dev_error(asr, dev_rows); print(f'step 0: dev error rate {100 * before:.2f}% ({len(dev_rows)} clips, before fine-tuning)', flush=True)
    n_skip = n_split = 0; recent = collections.deque(maxlen=500)
    core.train(); lm.train()
    while step < total:
        for b in batches(rows, waves, a.max_batch_seconds, rng):
            if step >= total: break
            f = lr_at(step, total, 0.03, 0.1)
            for g in opt.param_groups: g['lr'] = lrs[g['name']] * f
            opt.zero_grad(set_to_none=True)
            stats, splits, why = backward(core, b, rows, waves, ids)
            n_split += splits > 0; recent.append(stats is None)
            if stats is None:
                opt.zero_grad(set_to_none=True); step += 1; n_skip += 1; print(f'step {step}: skip batch ({why})', flush=True)
                if len(recent) >= 100 and sum(recent) / len(recent) > a.max_skip_rate:
                    raise SystemExit(f'stopped: {sum(recent)} of the last {len(recent)} batches were skipped (try a smaller --max-batch-seconds)')
                continue
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1.0); opt.step(); step += 1
            if step % 20 == 0: print(f'step {step}/{total} loss {float(stats[0]):.4f} ctc {float(stats[1]):.4f} ar {float(stats[5]):.4f} {time.time() - t0:.0f}s'
                                    + (f' (skipped {n_skip}, split {n_split})' if n_skip or n_split else ''), flush=True)
            if dev_rows and (step % a.eval_every == 0 or step == total):
                score = dev_error(asr, dev_rows); print(f'step {step}: dev error rate {100 * score:.2f}% ({len(dev_rows)} clips)', flush=True)
                if score < best:
                    best = score; keep_model(out); print(f'  best so far, saved to {out}', flush=True)
                    (out / 'dev.json').write_text(json.dumps(dict(step=step, error_rate=score, before=before)))
                core.train(); lm.train()
            if a.save_every and step % a.save_every == 0 and step < total:
                keep_model(last); (last / 'step.json').write_text(json.dumps(dict(step=step, best=best, before=before)))
                print(f'  latest state saved to {last}', flush=True)

    if not dev_rows: keep_model(out)
    if n_skip or n_split: print(f'skipped {n_skip} batches; split {n_split} batches to fit in memory')
    if torch.cuda.is_available(): print(f'peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
    print(f'done: {step} steps in {time.time() - t0:.0f}s' + (f'; best dev error rate {100 * best:.2f}% (before fine-tuning {100 * before:.2f}%), model in {out}' if dev_rows else f'; model in {out}'))


def dev_error(asr, rows):
    """error rate on the development rows, scored as in README.md (scoring.py) when its extras are installed"""
    asr.core.eval(); asr.core.ice.barbet.eval(); pairs = []
    inv = {v: k for k, v in LANGUAGE_TASK.items()}
    for r in rows: pairs.append((r['text'], asr.transcribe(r['audio'], language=inv[r['task']], instruction=r['instruction'])))
    try:
        from blackbear_ice.evaluation.scoring import error_rate
        return error_rate(pairs)
    except ImportError:    # pip install -e ".[eval]" for the README scoring; character error rate on the CTC text otherwise
        from blackbear_ice.evaluation.scoring import edit_distance
        from blackbear_ice.training.text import ctc_text
        err = n = 0
        for ref, hyp in pairs:
            r, h = ctc_text(ref).replace(' ', ''), ctc_text(hyp).replace(' ', ''); err += edit_distance(r, h); n += len(r)
        return err / max(1, n)


def save(core, lm, src, out, train_part):
    """the release layout, so BlackBearASR.from_pretrained(out) loads it; every tensor keeps the dtype it has in the release"""
    from safetensors import safe_open
    from safetensors.torch import save_file
    out = Path(out); (out / 'barbet').mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix in ('.json', '.yaml', '.txt') or f.name in ('LICENSE', 'NOTICE'): shutil.copy2(f, out / f.name)
    for f in (src / 'barbet').iterdir():
        if f.is_file() and f.name != 'model.safetensors': shutil.copy2(f, out / 'barbet' / f.name)

    def like(state, ref):        # cast to the dtypes of the release file (training keeps FP32 master weights)
        dt = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32}; have = {}
        if ref.exists():
            with safe_open(str(ref), framework='pt') as g: have = {k: dt.get(g.get_slice(k).get_dtype()) for k in g.keys()}
        return {k: v.detach().to(have.get(k) or v.dtype).cpu().contiguous().clone() for k, v in state.items()}
    save_file(like(core.ice.acoustic_state_dict(), src / 'acoustic.safetensors'), str(out / 'acoustic.safetensors'))
    save_file(like(core.aux.state_dict(), src / 'aux.safetensors'), str(out / 'aux.safetensors'))
    ref = src / 'barbet' / 'model.safetensors'
    if train_part == 'acoustic' and ref.exists():        # Barbet was frozen: the release file is still exact
        if not (out / 'barbet' / 'model.safetensors').exists(): shutil.copy2(ref, out / 'barbet' / 'model.safetensors')
    else:
        save_file(like({k: v for k, v in lm.state_dict().items() if k != 'lm_head.weight'}, ref), str(out / 'barbet' / 'model.safetensors'), metadata={'format': 'pt'})


if __name__ == '__main__': main()
