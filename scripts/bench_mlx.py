#!/usr/bin/env python3
"""Compare the PyTorch and MLX Barbet decoders and the MLX encoder on Apple Silicon: speed and identical output.

    python scripts/bench_mlx.py a.wav b.wav ...  [--model OpenFormosa/blackbear-asr] [--torch-device mps]

Runs every file through the PyTorch decoder first (the reference), then the MLX decoder in
bfloat16, bfloat16 + int8 and bfloat16 + int4 (PyTorch encoder on MPS), then bfloat16 + int8 with the MLX
encoder as well, and prints per-run median encode / decode times and how many transcripts are identical to
the reference.  (Memory over many recordings: scripts/bench_mlx_memory.py.)
"""
import argparse, gc, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from blackbear_ice.api import BlackBearASR, TRANSCRIBE, load_audio   # noqa: E402


def run(asr, waves, sync):
    enc, dec, texts = [], [], []
    for w in waves:
        t = time.perf_counter(); a = asr._audio_embeddings(w, 'asr_zh'); sync(); t1 = time.perf_counter()
        texts.append(asr._decode(a, TRANSCRIBE['asr_zh'])); t2 = time.perf_counter()
        enc.append(t1 - t); dec.append(t2 - t1)
    return statistics.median(enc), statistics.median(dec), texts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('audio', nargs='+'); ap.add_argument('--model', default='OpenFormosa/blackbear-asr')
    ap.add_argument('--torch-device', default='mps', help='device of the PyTorch reference (mps or cpu)')
    a = ap.parse_args()
    import torch
    waves = [load_audio(p) for p in a.audio]
    secs = statistics.median(len(w) / 16000 for w in waves)

    def sync_for(dev):
        return (lambda: torch.mps.synchronize()) if dev == 'mps' else (lambda: None)

    configs = [('torch fp32', dict(decoder='torch', device=a.torch_device))]
    for name, q in (('mlx bf16', None), ('mlx bf16+int8', 8), ('mlx bf16+int4', 4)):
        configs.append((name, dict(decoder='mlx', mlx_quantize=q)))
    configs.append(('mlx bf16+int8, mlx enc', dict(decoder='mlx', encoder='mlx')))
    ref = None
    print(f'{len(waves)} files, median {secs:.1f} s of audio each')
    for name, kw in configs:
        asr = BlackBearASR.from_pretrained(a.model, **kw)
        sync = sync_for(asr.device.type)
        run(asr, waves[:1], sync)                       # warm-up
        enc, dec, texts = run(asr, waves, sync)
        ref = ref or texts
        same = sum(x == y for x, y in zip(texts, ref))
        print(f'{name:<22} encoder ({"mlx" if asr.mlx_encoder else asr.device.type}) {enc * 1000:6.0f} ms   decoder {dec * 1000:6.0f} ms   '
              f'identical to reference {same}/{len(texts)}', flush=True)
        for x, y, p in zip(texts, ref, a.audio):
            if x != y: print(f'    {Path(p).name}: {x}  | reference: {y}')
        del asr; gc.collect()
    print('reference transcripts:'); [print(f'    {Path(p).name}: {t}') for p, t in zip(a.audio, ref)]


if __name__ == '__main__': main()
