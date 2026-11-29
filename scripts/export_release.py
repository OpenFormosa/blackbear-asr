#!/usr/bin/env python3
"""Make the public release folder from a training checkpoint (run on the machine that holds the checkpoint and the Barbet base folder).

    python scripts/export_release.py --checkpoint artifacts/runs/tw_s3_r12avg/last4.pt \
        --barbet artifacts/barbet --tokenizer artifacts/tw/acoustic_tokenizer.json --out dist/blackbear-asr

What goes in (see src/blackbear_ice/api.py for the layout): weights as safetensors, the encoder config, the acoustic tokenizer, and the
Barbet code / config / tokenizer next to the fine-tuned Barbet weights.
What stays out on purpose: the checkpoint's `metadata` (run config with internal paths and data source names, averaging inputs, sampler
state), the optimizer, every intermediate checkpoint.  The script refuses to write if any written text file mentions a path of the
training machine.
"""
import argparse, hashlib, json, re, shutil, sys
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
BARBET_KEEP = ('*.json', '*.py', 'merges.txt', '*.model', 'LICENSE*', 'NOTICE*')   # code, config, tokenizer; never the base weights
BARBET_SKIP = {'SOURCE.txt', 'INFERENCE.txt', 'requirements-inference.txt', 'README.md', 'release_manifest.json', 'package_validation.json',
               'conversion_report.json', 'evaluation_summary.json', 'mt-export.json'}   # provenance / training notes: not needed to load the model
SUSPECT = re.compile(r'/mnt/|/home/|/Users/|artifacts/|cnode|slurm', re.I)


def contiguous(state, dtype=None):
    out = {}
    for k, v in state.items():
        v = v.detach().cpu()
        if dtype is not None and v.is_floating_point(): v = v.to(dtype)
        out[k] = v.contiguous().clone()      # no shared storage (safetensors refuses tied tensors)
    return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True); ap.add_argument('--barbet', required=True, help='folder of the Barbet base the run started from')
    ap.add_argument('--tokenizer', help='acoustic_tokenizer.json of the run (its size must match the CTC heads); without it the folder is marked provisional'); ap.add_argument('--config', help='encoder config.yaml (default: next to the checkpoint)')
    ap.add_argument('--out', required=True); ap.add_argument('--lm-dtype', choices=['float32', 'bfloat16'], default='float32',
                    help='float32 = the evaluated weights bit for bit; bfloat16 halves the download (about 2.2 GB instead of 4.5 GB)')
    ap.add_argument('--provisional', action='store_true', help='mark the folder as a local test build (e.g. a stand-in Barbet tokenizer); upload_hf.sh refuses it')
    a = ap.parse_args()
    out = Path(a.out); assert not out.exists() or not any(out.iterdir()), f'{out} is not empty'
    (out / 'barbet').mkdir(parents=True, exist_ok=True)

    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    for k in ('model', 'aux', 'lm'): assert ck.get(k), f'checkpoint has no {k!r} part (needs a full fine-tuned S3 checkpoint)'
    run = ck['metadata']['run_config']; assert run.get('stage') == 's3' and run.get('lm', 'full') == 'full', 'only full fine-tuned S3 checkpoints'

    # 1. acoustic side and auxiliary heads
    save_file(contiguous(ck['model']), str(out / 'acoustic.safetensors'))
    save_file(contiguous(ck['aux']), str(out / 'aux.safetensors'))
    # 2. Barbet: base code / config / tokenizer + the fine-tuned weights (tied head stored once, as in training)
    for pat in BARBET_KEEP:
        for f in Path(a.barbet).glob(pat):
            if f.name not in BARBET_SKIP: shutil.copy2(f, out / 'barbet' / f.name)
    lm = {k: v for k, v in ck['lm'].items() if k != 'lm_head.weight'}
    save_file(contiguous(lm, getattr(torch, a.lm_dtype)), str(out / 'barbet' / 'model.safetensors'), metadata={'format': 'pt'})
    # 3. encoder config and CTC vocabulary
    shutil.copy2(a.config or Path(a.checkpoint).parent / 'config.yaml', out / 'encoder_config.yaml')
    ctc_width = ck['model']['heads.ctc.weight'].shape[0] if 'heads.ctc.weight' in ck['model'] else None
    if a.tokenizer:
        from tokenizers import Tokenizer
        vocab = Tokenizer.from_file(str(a.tokenizer)).get_vocab_size()
        if ctc_width and vocab and vocab != ctc_width and vocab + 1 != ctc_width:
            raise SystemExit(f'{a.tokenizer} has {vocab} entries but the CTC heads are {ctc_width} wide: wrong tokenizer for this checkpoint')
        shutil.copy2(a.tokenizer, out / 'acoustic_tokenizer.json')
    else:
        print('warning: no --tokenizer; inference works, fine-tuning does not, and the folder is marked provisional (upload_hf.sh refuses it)')
    # 4. what the loader needs, nothing else: the loss keys decide which auxiliary heads exist
    loss = {'ar': 1.0, 'ctc': 0.3, 'anchor': 0.1}
    aux_keys = {k.split('.')[0] for k in ck['aux']}
    if 'prosody' in aux_keys: loss['prosody'] = 0.1
    if 'spk' in aux_keys: loss['speaker'] = 0.05
    meta = {'name': 'BlackBear-ASR', 'format_version': 1, 'sample_rate': 16000, 'chunk_ms': 640, 'lm_dtype': a.lm_dtype, 'loss': loss}
    if not a.tokenizer or a.provisional: meta['provisional'] = True
    # config.json at the top level is the file the Hugging Face Hub counts downloads by (hf.co/docs/hub/models-download-stats);
    # blackbear_asr.json keeps the same content for code released before config.json existed
    for name in ('config.json', 'blackbear_asr.json'):
        (out / name).write_text(json.dumps(meta, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    del ck

    # 5. safety net: no training-machine path or data-source name in the text files we wrote
    bad = []
    for f in sorted(out.rglob('*')):   # every text file we wrote or copied, not only our own
        if not f.is_file() or f.suffix in ('.safetensors',) or f.stat().st_size > 50_000_000: continue
        for i, line in enumerate(f.read_text(encoding='utf-8', errors='ignore').splitlines(), 1):
            if SUSPECT.search(line): bad.append(f'{f.relative_to(out)}:{i}: {line.strip()[:160]}')
    if bad: sys.exit('refusing: internal paths in the release files\n' + '\n'.join(bad))
    sums = {str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}
    (out / 'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k, v in sums.items()))
    size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) / 1e9
    print(f'wrote {out} ({size:.2f} GB). Next: copy release/hf/README.md and LICENSE into it, review, then upload (release/upload_hf.sh).')


if __name__ == '__main__': main()
