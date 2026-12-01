#!/usr/bin/env python3
"""Memory of a long-running process on Apple Silicon: recognise recordings of random lengths one after another, PyTorch MPS
encoder vs MLX encoder (the decoder is MLX in both).

    python scripts/bench_mlx_memory.py                          # both encoders, 120 recordings each, speech made with macOS `say`
    python scripts/bench_mlx_memory.py --encoder mlx --runs 300 a.wav b.wav     # one encoder, your own recordings (30 s or more in total)

Each encoder runs in its own process.  After every --every recordings it prints
    footprint   phys_footprint of the process (the "Memory" column of Activity Monitor)
    mps driver  torch.mps.driver_allocated_memory(): all Metal memory of the process, MLX's included
    mlx active  mx.get_active_memory(): MLX arrays in use      mlx cache  mx.get_cache_memory(): freed MLX buffers kept for reuse
With encoder=torch the footprint keeps climbing (new lengths are never released by the MPS backend), with encoder=mlx it stays flat.
MLX keeps freed buffers in a cache that, for ever-new lengths, grows towards a very large default limit (decoder='mlx' does this too), so
both runs cap it with mx.set_cache_limit(--mlx-cache-gb) to show the PyTorch MPS growth on its own; 0 leaves MLX's default.
"""
import argparse, ctypes, ctypes.util, os, subprocess, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

# Mandarin sentences, spoken by the macOS voice Meijia when no recordings are given (about 50 s in total)
SENTENCES = ['明天早上的高鐵票已經訂好了，記得提早出門。', '這家咖啡店的拿鐵很好喝，週末常常大排長龍。', '請問最近的捷運站要怎麼走，大概需要幾分鐘？',
             '颱風快要來了，大家出門前記得檢查家裡的門窗。', '我們公司下個月會推出新的產品，歡迎大家來試用。', '小明昨天晚上看了一場很精彩的棒球比賽。',
             '圖書館每天早上九點開門，晚上八點關門。', '她把行李放進後車廂，然後發動引擎往南部出發。', '這份報告需要在星期五以前完成，請各位同仁多多配合。',
             '夏天的夜市總是擠滿了人，大家都在排隊買冰。', '老師提醒同學，下星期一要交作業。', '台北一零一大樓的跨年煙火非常壯觀。']


class Rusage(ctypes.Structure):    # struct rusage_info_v0 of <libproc.h>
    _fields_ = [('uuid', ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in
                ('user', 'system', 'pkg_idle', 'interrupt', 'pageins', 'wired', 'resident', 'phys_footprint', 'start', 'exit')]


def footprint_mb() -> float:
    """phys_footprint of this process in MB (macOS proc_pid_rusage)"""
    r = Rusage()
    if ctypes.CDLL(ctypes.util.find_library('c')).proc_pid_rusage(os.getpid(), 0, ctypes.byref(r)): raise OSError('proc_pid_rusage failed')
    return r.phys_footprint / 2 ** 20


def speech_with_say():
    """the sentences above through macOS `say` (voice Meijia), concatenated, 16 kHz int16"""
    import numpy as np
    from blackbear_ice.api import load_audio
    with tempfile.TemporaryDirectory() as d:
        waves = []
        for i, text in enumerate(SENTENCES):
            out = Path(d) / f'{i}.aiff'; subprocess.run(['say', '-v', 'Meijia', '-o', str(out), text], check=True)
            waves.append(load_audio(out))
    return np.concatenate(waves)


def run(a):
    import numpy as np, torch
    import mlx.core as mx
    from blackbear_ice.api import BlackBearASR, SAMPLE_RATE, load_audio
    source = np.concatenate([load_audio(p) for p in a.audio]) if a.audio else speech_with_say()
    if len(source) < 28 * SAMPLE_RATE: sys.exit('need at least 28 s of audio to cut random 1.5-27 s pieces from')
    rng = np.random.default_rng(a.seed)
    lengths = (int((a.fixed_seconds or rng.uniform(1.5, 27)) * SAMPLE_RATE) for _ in range(a.runs))
    pieces = [(int(rng.integers(0, len(source) - n)), n) for n in lengths]
    if a.mlx_cache_gb: mx.set_cache_limit(int(a.mlx_cache_gb * 2 ** 30))
    asr = BlackBearASR.from_pretrained(a.model, decoder='mlx', encoder=a.encoder)
    mps = torch.backends.mps.is_available()

    def row(label, secs=None):
        driver = torch.mps.driver_allocated_memory() / 2 ** 20 if mps else float('nan')
        print(f'{label:>9} {footprint_mb():10.0f} {driver:11.0f} {mx.get_active_memory() / 2 ** 20:11.0f} {mx.get_cache_memory() / 2 ** 20:10.0f}'
              f'  {"" if secs is None else f"{secs:.2f}"}', flush=True)
    print(f'encoder={a.encoder} (decoder=mlx), {a.runs} recordings of {f"{a.fixed_seconds:g} s" if a.fixed_seconds else "1.5-27 s"} '
          f'({len({n for _, n in pieces})} distinct lengths); MB\n'
          f'{"recordings":>9} {"footprint":>10} {"mps driver":>11} {"mlx active":>11} {"mlx cache":>10}  s/recording (last {a.every})')
    row('loaded'); points, times = [], []
    for i, (start, n) in enumerate(pieces, 1):
        t = time.perf_counter(); asr.transcribe(source[start:start + n], sample_rate=SAMPLE_RATE); times.append(time.perf_counter() - t)
        if i % a.every == 0: row(str(i), sum(times[-a.every:]) / a.every); points.append((i, footprint_mb()))
    if len(points) > 2:
        x, y = zip(*points[1:]); slope = np.polyfit(x, y, 1)[0]      # the first point is the warm-up
        print(f'footprint from recording {x[0]} on: {min(y):.0f} to {max(y):.0f} MB, trend {slope:+.1f} MB per recording ({y[-1] - y[0]:+.0f} MB in total)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('audio', nargs='*', help='recordings to cut pieces from (default: speech synthesized with macOS `say`)')
    ap.add_argument('--model', default='OpenFormosa/blackbear-asr'); ap.add_argument('--encoder', choices=['torch', 'mlx', 'both'], default='both')
    ap.add_argument('--runs', type=int, default=120); ap.add_argument('--every', type=int, default=20); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fixed-seconds', type=float, help='cut every piece to this length instead of random 1.5-27 s: the control, the growth needs new lengths')
    ap.add_argument('--mlx-cache-gb', type=float, default=2, help='limit of the MLX buffer cache in GiB (0 = MLX default)')
    a = ap.parse_args()
    if a.encoder != 'both': return run(a)
    for enc in ('torch', 'mlx'):      # one process each, so that neither starts with the other's memory
        subprocess.run([sys.executable, __file__, '--encoder', enc, '--model', a.model, '--runs', str(a.runs), '--every', str(a.every),
                        '--seed', str(a.seed), '--mlx-cache-gb', str(a.mlx_cache_gb),
                        *(['--fixed-seconds', str(a.fixed_seconds)] if a.fixed_seconds else []), *a.audio], check=True); print()


if __name__ == '__main__': main()
