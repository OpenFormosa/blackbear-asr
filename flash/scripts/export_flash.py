#!/usr/bin/env python3
"""Cut BlackBear-Flash-ASR out of a BlackBear-ASR release folder (needs blackbear-asr installed: pip install -e ../blackbear-asr).

    python scripts/export_flash.py --source OpenFormosa/blackbear-asr --stages 1 --out dist/blackbear-flash-asr

--stages 1  encoder stage A (4 blocks, 50 Hz) + the CTC head that BlackBear-ASR trains on it to the end (0.3 x CTC in every stage)
--stages 3  the whole encoder (18 blocks, 12.5 Hz) + the auxiliary CTC head on its output (aux.safetensors `ctc12`)
--stages 2  stages A-B (10 blocks, 25 Hz) + auxiliary head `ctc25`
The instruction that conditions the encoder is computed once per language with the BlackBear-ASR instruction encoder and stored
as a fixed tensor; the language model and its vocabulary table are left out.  The script checks that the cut model gives the same
CTC logits as the full model on a test signal before writing anything.
"""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from blackbear_flash.model import FlashConfig, FlashModel   # noqa: E402

LANG_TASK = {'zh': 'asr_zh', 'nan': 'asr_nan', 'auto': 'asr_auto', 'hak': 'asr_hak', 'en': 'asr_en', 'ja': 'asr_ja'}
HEAD = {1: ('heads', 'ctc', 'h50'), 2: ('aux', 'ctc25', 'h25'), 3: ('aux', 'ctc12', 'h12')}


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', default='OpenFormosa/blackbear-asr', help='BlackBear-ASR release folder or Hugging Face repo id')
    ap.add_argument('--stages', type=int, choices=[1, 2, 3], default=1)
    ap.add_argument('--out', required=True); ap.add_argument('--dtype', choices=['float32', 'bfloat16'], default='float32')
    ap.add_argument('--weights', help='use the encoder + head of a fine-tuned flash checkpoint instead (model.safetensors)')
    a = ap.parse_args()
    from blackbear_ice.api import BlackBearASR
    from blackbear_ice.training.text import TASKS

    full = BlackBearASR.from_pretrained(a.source, device='cpu'); core = full.core
    src = Path(a.source) if Path(a.source).exists() else None
    if src is None:
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(a.source, allow_patterns=['acoustic_tokenizer.json', 'encoder_config.yaml', 'config.json']))
    ecfg = core.ice.config
    cfg = FlashConfig(model_dim=ecfg.model_dim, attention_heads=ecfg.attention_heads, ffn_hidden=ecfg.ffn_hidden,
                      blocks_per_stage=list(ecfg.blocks_per_stage[:a.stages]), left_windows_ms=list(ecfg.left_windows_ms[:a.stages]),
                      conditioner_dim=ecfg.conditioner_dim, sample_rate=ecfg.sample_rate, n_mels=ecfg.n_mels, win_length=ecfg.win_length,
                      hop_length=ecfg.hop_length, chunk_ms=ecfg.chunk_ms, vocab_size=ecfg.acoustic_vocab_size)
    assert ecfg.conditioning == 'query_gated' and ecfg.lm_audio_rate == 12.5

    # weights: rename, keep only what the cut model uses
    enc = core.encoder.state_dict(); part, head, key = HEAD[a.stages]
    state = {f'input_conv.{k[len("input_conv."):]}': v for k, v in enc.items() if k.startswith('input_conv.')}
    for k, v in enc.items():
        if k.startswith('stages.') and int(k.split('.')[1]) < a.stages and '.text_residual.' not in k: state[k] = v
        if k.startswith('down.') and int(k.split('.')[1]) < a.stages - 1: state[k] = v
    hs = (core.heads if part == 'heads' else core.aux[head]).state_dict()
    if part == 'heads': hs = {k[len('ctc.'):]: v for k, v in hs.items() if k.startswith('ctc.')}
    state.update({f'ctc.{k}': v for k, v in hs.items()})
    flash = FlashModel(cfg)
    if a.weights:
        flash.load_flash(a.weights)
    else:
        missing, unexpected = flash.load_state_dict(state, strict=False)
        assert not missing and not unexpected, (missing, unexpected)
    with torch.no_grad():
        for lang, task in LANG_TASK.items():
            flash.prompts[lang] = core.conditioner(TASKS[task][0] or '', TASKS[task][1]).acoustic_tokens[0].float().clone()
    flash.eval()

    # equivalence check on a deterministic test signal (chirp + noise, 7.3 s, 16 kHz), two languages
    if not a.weights:
        t = np.arange(int(7.3 * 16000)) / 16000; rng = np.random.default_rng(0)
        w = (0.3 * np.sin(2 * np.pi * (200 + 300 * t) * t) + 0.05 * rng.standard_normal(len(t))).astype(np.float32)
        w16 = torch.from_numpy((np.clip(w, -1, 1) * 32767).astype(np.int16))[None]
        with torch.no_grad():
            for lang in ('zh', 'nan'):
                out = core.encode(w16, torch.tensor([w16.shape[1]]), 16000, [LANG_TASK[lang]])
                ref = (core.heads.ctc if part == 'heads' else core.aux[head])(out[key])[0, :int(out['n' + key[1:]][0])]
                got, n = flash(w16.float() / 32768., torch.tensor([w16.shape[1]]), 16000, [lang])
                got = got[0, :int(n[0])]
                diff = (got - ref).abs().max().item()
                print(f'{lang}: max |logit difference| vs BlackBear-ASR = {diff:.2e} over {got.shape[0]} frames')
                assert got.shape == ref.shape and diff < 1e-3, 'cut model does not reproduce the full model'

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    save_file(flash.flash_state_dict(getattr(torch, a.dtype)), str(out / 'model.safetensors'), metadata={'format': 'pt'})
    tok = src / 'acoustic_tokenizer.json'; (out / 'tokenizer.json').write_bytes(tok.read_bytes())
    n_params = sum(p.numel() for p in flash.parameters())
    meta = {'model_type': 'blackbear-flash-asr', 'version': '1.0.0', 'model': cfg.to_dict(), 'parameters': n_params,
            'languages': sorted(flash.prompts), 'derived_from': 'OpenFormosa/blackbear-asr', 'decoding': 'greedy CTC, no punctuation',
            'frame_seconds': cfg.frame_seconds, 'weights_dtype': a.dtype}
    (out / 'config.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    files = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'manifest.json'}
    (out / 'manifest.json').write_text(json.dumps({'files': files}, indent=2) + '\n')
    print(f'wrote {out}: {n_params:,} parameters, {(out / "model.safetensors").stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__': main()
