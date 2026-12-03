#!/usr/bin/env python3
"""Fine-tune BlackBear-Flash-ASR on your own recordings (CTC loss only; no language model, so it fits a small GPU).

    python scripts/finetune.py --model OpenFormosa/blackbear-flash-asr --train data/train.jsonl --dev data/dev.jsonl \
        --out runs/my-flash --train-part all --steps 1500

Manifest: one JSON per line, {"audio": "clips/0001.wav", "text": "逐字稿", "language": "zh"} (paths relative to the manifest; the
same format as BlackBear-ASR's scripts/prepare_manifest.py).  The target is the transcript without punctuation (ctc_text below),
tokenized with the model's own tokenizer.json; the tokenizer never changes, so the fine-tuned folder loads like the original.
--train-part head   only the CTC output layer (5.3 M parameters): cheapest, for new words in a known kind of audio
--train-part top    the last encoder block + the CTC layer
--train-part all    the whole model: new microphones, rooms, accents
The dev set is scored every --eval-every steps with the same error rate as README.md; the best checkpoint is kept in --out.
"""
import argparse, json, math, random, re, shutil, sys, time, unicodedata
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from blackbear_flash.api import BlackBearFlash, load_audio, SAMPLE_RATE  # noqa: E402
from blackbear_flash.scoring import error_rate  # noqa: E402

_SPACE_CJK = re.compile(r'(?<=[⺀-鿿豈-﫿])\s+|\s+(?=[⺀-鿿豈-﫿])')


def ctc_text(text):
    """Target of the CTC head (as in BlackBear-ASR training): NFKC, punctuation and symbols removed except '%' and a decimal point
    between digits, spaces only between non-CJK words."""
    t = unicodedata.normalize('NFKC', text or ''); out = []
    for i, ch in enumerate(t):
        c = unicodedata.category(ch)
        if c[0] in 'LNM' or ch == '%': out.append(ch)
        elif ch == '.' and 0 < i < len(t) - 1 and t[i - 1].isdigit() and t[i + 1].isdigit(): out.append(ch)
        else: out.append(' ')
    return _SPACE_CJK.sub('', ' '.join(''.join(out).split()))


def read_manifest(path):
    base = Path(path).resolve().parent; rows = []
    for line in open(path, encoding='utf-8'):
        if not line.strip(): continue
        r = json.loads(line); p = Path(r['audio']); r['audio'] = str(p if p.is_absolute() else base / p); rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='OpenFormosa/blackbear-flash-asr'); ap.add_argument('--train', required=True)
    ap.add_argument('--dev', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--train-part', choices=['head', 'top', 'all'], default='all')
    ap.add_argument('--steps', type=int, default=1500); ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--batch-seconds', type=float, default=240.); ap.add_argument('--max-seconds', type=float, default=30.)
    ap.add_argument('--eval-every', type=int, default=250); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--device')
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    asr = BlackBearFlash.from_pretrained(a.model, device=a.device); model = asr.model; tok = asr.tokenizer; dev = asr.device
    src = Path(a.model) if Path(a.model).exists() else None
    if src is None:
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(a.model))

    # data: audio in memory as int16 (1 h of 16 kHz audio = 115 MB)
    train = []
    for r in read_manifest(a.train):
        w = load_audio(r['audio']); ids = tok.encode(ctc_text(r['text'])).ids
        if not ids or len(w) > a.max_seconds * SAMPLE_RATE: continue
        train.append((w, ids, r.get('language', 'zh')))
    dev_rows = read_manifest(a.dev)
    print(f'{len(train)} training clips ({sum(len(w) for w, _, _ in train) / SAMPLE_RATE / 3600:.2f} h), {len(dev_rows)} dev clips')

    def evaluate():
        model.eval(); pairs = []
        by_lang = {}
        for r in dev_rows: by_lang.setdefault(r.get('language', 'zh'), []).append(r)
        for lang, rs in by_lang.items():
            hyps = asr.transcribe_batch([r['audio'] for r in rs], language=lang)
            pairs += [(r['text'], h) for r, h in zip(rs, hyps)]
        return 100 * error_rate(pairs)

    model.requires_grad_(False)
    if a.train_part == 'all': model.requires_grad_(True)
    elif a.train_part == 'top': model.stages[-1][-1].requires_grad_(True); model.ctc.requires_grad_(True)
    else: model.ctc.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f'training {sum(p.numel() for p in params):,} of {sum(p.numel() for p in model.parameters()):,} parameters ({a.train_part})')
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / 100) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / a.steps))))

    def batches():
        while True:
            order = sorted(range(len(train)), key=lambda i: len(train[i][0]) + random.random() * SAMPLE_RATE); groups = []; cur = []
            for i in order:
                if cur and (len(cur) + 1) * len(train[i][0]) > a.batch_seconds * SAMPLE_RATE: groups.append(cur); cur = []
                cur.append(i)
            if cur: groups.append(cur)
            random.shuffle(groups)
            yield from groups

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for f in ('config.json', 'tokenizer.json'): shutil.copy2(src / f, out / f)
    best = evaluate(); print(f'step 0 dev error rate {best:.2f}%'); json.dump({'step': 0, 'dev_error_rate': best}, open(out / 'best.json', 'w'))
    save_file(model.flash_state_dict(), str(out / 'model.safetensors'), metadata={'format': 'pt'})
    amp = dev.type == 'cuda'; t0 = time.time(); it = batches(); step = 0
    while step < a.steps:
        g = next(it); model.train()
        by_lang = {}
        for i in g: by_lang.setdefault(train[i][2], []).append(i)
        opt.zero_grad(set_to_none=True); total = 0.; n_rows = 0
        for lang, rows in by_lang.items():
            n = torch.tensor([len(train[i][0]) for i in rows]); x = torch.zeros(len(rows), int(n.max()))
            for k, i in enumerate(rows): x[k, :len(train[i][0])] = torch.from_numpy(train[i][0].astype(np.float32) / 32768.)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                logits, frames = model(x.to(dev), n.to(dev), SAMPLE_RATE, [lang] * len(rows))
            tl = torch.tensor([len(train[i][1]) for i in rows]); tgt = torch.zeros(len(rows), int(tl.max()), dtype=torch.long)
            for k, i in enumerate(rows): tgt[k, :tl[k]] = torch.tensor(train[i][1])
            lp = logits.float().log_softmax(-1).transpose(0, 1)
            loss = F.ctc_loss(lp, tgt.to(dev), frames, tl.to(dev), blank=0, reduction='none', zero_infinity=True) / tl.to(dev)
            loss = loss.sum() / len(g); loss.backward(); total += loss.item() * len(g); n_rows += len(rows)
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); step += 1
        if step % 20 == 0: print(f'step {step}/{a.steps} ctc {total / n_rows:.4f} {time.time() - t0:.0f}s', flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            e = evaluate(); print(f'step {step} dev error rate {e:.2f}% (best {best:.2f}%)', flush=True)
            if e < best:
                best = e; save_file(model.flash_state_dict(), str(out / 'model.safetensors'), metadata={'format': 'pt'})
                json.dump({'step': step, 'dev_error_rate': e}, open(out / 'best.json', 'w'))
    print(f'done: best dev error rate {best:.2f}%, saved in {out}')


if __name__ == '__main__': main()
