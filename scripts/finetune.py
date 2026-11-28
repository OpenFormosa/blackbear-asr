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
    all      encoder, bridge, heads and every Barbet weight (as in the release training; needs about 60-80 GB for 30 s clips)
    acoustic encoder, bridge and heads only; Barbet frozen (fits a 24 GB GPU, best for a new accent / microphone / noise)
The output folder has the release layout, so BlackBearASR.from_pretrained(out) loads it.
"""
import argparse, json, math, random, shutil, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / 'src'))
from blackbear_ice.api import BlackBearASR, LANGUAGE_TASK, TRANSCRIBE, load_audio   # noqa: E402


def read_manifest(path):
    rows = []; base = Path(path).resolve().parent
    for i, line in enumerate(open(path, encoding='utf-8'), 1):
        if not line.strip(): continue
        r = json.loads(line); lang = r.get('language', 'zh')
        if lang not in LANGUAGE_TASK: raise SystemExit(f'{path}:{i}: language must be one of {sorted(LANGUAGE_TASK)}')
        p = Path(r['audio']); p = p if p.is_absolute() else base / p
        rows.append(dict(audio=str(p), text=r['text'], task=LANGUAGE_TASK[lang], instruction=r.get('instruction') or TRANSCRIBE[LANGUAGE_TASK[lang]]))
    return rows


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='release folder or Hugging Face repo id'); ap.add_argument('--train', required=True); ap.add_argument('--dev')
    ap.add_argument('--out', required=True); ap.add_argument('--train-part', choices=['all', 'acoustic'], default='acoustic')
    ap.add_argument('--epochs', type=float, default=3); ap.add_argument('--max-batch-seconds', type=float, default=120)
    ap.add_argument('--lr-encoder', type=float, default=1.5e-5); ap.add_argument('--lr-new', type=float, default=5e-5); ap.add_argument('--lr-lm', type=float, default=2.5e-6)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--eval-every', type=int, default=200)
    a = ap.parse_args()
    from safetensors.torch import save_file
    from blackbear_ice.data.tokenizer import AcousticTokenizer
    from blackbear_ice.training.twdata import ctc_text
    from blackbear_ice.training.twtrain import lr_at

    torch.manual_seed(a.seed); rng = random.Random(a.seed)
    asr = BlackBearASR.from_pretrained(a.model); core = asr.core; lm = core.ice.barbet; dev = asr.device
    src = Path(a.model) if Path(a.model).exists() else None
    if src is None:
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(a.model, allow_patterns=['*.json', '*.yaml', '*.py', '*.txt', '*.model', 'LICENSE*', 'NOTICE*', 'README.md']))
    actok = AcousticTokenizer.load(src / 'acoustic_tokenizer.json')

    rows = read_manifest(a.train); waves = [load_audio(r['audio']) for r in rows]; ids = [actok.encode(ctc_text(r['text'])) for r in rows]
    keep = [i for i in range(len(rows)) if ids[i] and 16000 <= len(waves[i]) <= 30 * 16000]
    print(f'{len(keep)} of {len(rows)} training clips kept (1-30 s, non-empty text)'); rows = [rows[i] for i in keep]; waves = [waves[i] for i in keep]; ids = [ids[i] for i in keep]
    dev_rows = read_manifest(a.dev)[:200] if a.dev else []

    # parameter groups as in training: acoustic encoder, new modules (bridge / heads / aux), Barbet
    core.requires_grad_(True); lm.requires_grad_(a.train_part == 'all')
    lm.gradient_checkpointing_enable({'use_reentrant': False})   # Barbet layers are recomputed in the backward pass (gradients reach the encoder through it)
    groups = {'encoder': [], 'new': [], 'lm': []}
    for n, p in core.named_parameters():
        if not p.requires_grad: continue
        groups['lm' if n.startswith('barbet.') else 'encoder' if n.startswith('encoder.') else 'new'].append(p)
    if a.train_part == 'all' and not groups['lm']: groups['lm'] = [p for p in lm.parameters() if p.requires_grad]
    lrs = {'encoder': a.lr_encoder, 'new': a.lr_new, 'lm': a.lr_lm}
    opt = torch.optim.AdamW([dict(params=v, lr=lrs[k], name=k) for k, v in groups.items() if v], betas=(0.9, 0.98), weight_decay=0.01)
    print({k: sum(p.numel() for p in v) for k, v in groups.items()}, 'trainable parameters')

    steps_per_epoch = len(batches(rows, waves, a.max_batch_seconds, random.Random(0))); total = max(1, math.ceil(a.epochs * steps_per_epoch)); step = 0; t0 = time.time()
    core.train(); lm.train()
    while step < total:
        for b in batches(rows, waves, a.max_batch_seconds, rng):
            if step >= total: break
            f = lr_at(step, total, 0.03, 0.1)
            for g in opt.param_groups: g['lr'] = lrs[g['name']] * f
            x = collate(b, rows, waves, ids)
            loss, stats = core(x['wave'], x['n_src'], x['tokens'], x['token_len'], 16000, x['texts'], x['tasks'], x['instructions'])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1.0); opt.step(); step += 1
            if step % 20 == 0: print(f'step {step}/{total} loss {float(stats[0]):.4f} ctc {float(stats[1]):.4f} ar {float(stats[5]):.4f} {time.time() - t0:.0f}s', flush=True)
            if dev_rows and (step % a.eval_every == 0 or step == total):
                core.eval(); lm.eval(); err = n = 0
                for r in dev_rows:
                    hyp = asr.transcribe(r['audio'], language={v: k for k, v in LANGUAGE_TASK.items()}[r['task']])
                    ref, h = ctc_text(r['text']).replace(' ', ''), ctc_text(hyp).replace(' ', '')
                    d = list(range(len(h) + 1))
                    for i, c in enumerate(ref, 1):
                        e = [i] + [0] * len(h)
                        for j, y in enumerate(h, 1): e[j] = min(d[j] + 1, e[j - 1] + 1, d[j - 1] + (c != y))
                        d = e
                    err += d[-1]; n += len(ref)
                print(f'step {step}: dev CER {100 * err / max(1, n):.2f}% ({len(dev_rows)} clips)', flush=True)
                core.train(); lm.train()

    # save in the release layout
    out = Path(a.out); (out / 'barbet').mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix in ('.json', '.yaml', '.txt') or f.name in ('LICENSE', 'NOTICE'): shutil.copy2(f, out / f.name)
    for f in (src / 'barbet').iterdir():
        if f.is_file() and f.name != 'model.safetensors': shutil.copy2(f, out / 'barbet' / f.name)
    cpu = lambda s: {k: v.detach().cpu().contiguous().clone() for k, v in s.items()}
    save_file(cpu(core.ice.acoustic_state_dict()), str(out / 'acoustic.safetensors')); save_file(cpu(core.aux.state_dict()), str(out / 'aux.safetensors'))
    save_file(cpu({k: v for k, v in lm.state_dict().items() if k != 'lm_head.weight'}), str(out / 'barbet' / 'model.safetensors'), metadata={'format': 'pt'})
    print('wrote', out)


if __name__ == '__main__': main()
