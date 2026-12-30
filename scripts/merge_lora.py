#!/usr/bin/env python3
"""Turn a LoRA adapter folder (scripts/finetune.py --train-part lora) into a full release folder.

    python scripts/merge_lora.py runs/my-lora --out runs/my-lora-merged

transcribe.py and evaluate.py read the adapter folder directly; merge when the model should run without its base model, on Apple Silicon
with --decoder mlx, or as the start of another fine-tuning.  Merged weights are rounded to the dtypes of the base release.
"""
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from blackbear_ice.api import BlackBearASR   # noqa: E402
from blackbear_ice.training.lora import read_config   # noqa: E402
from finetune import save   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('adapter', help='folder with lora.safetensors and lora_config.json'); ap.add_argument('--out', required=True)
    a = ap.parse_args(); out = Path(a.out); config = read_config(a.adapter)
    if config is None: ap.error(f'{a.adapter} has no lora_config.json')
    if out.exists() and any(out.iterdir()): ap.error(f'{out} is not empty')
    asr = BlackBearASR.from_pretrained(a.adapter, device='cpu'); src = Path(config['base_model'])
    if not src.exists():
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(config['base_model'], revision=config['base_revision']))
    lm_changed = any(t.startswith('lm-') for t in config['targets'])
    save(asr.core, asr.core.ice.barbet, src, out, 'all' if lm_changed else 'acoustic'); print(f'merged model in {out}')


if __name__ == '__main__': main()
