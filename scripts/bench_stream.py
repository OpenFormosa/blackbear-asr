"""Time of each stream() step against the length of the recording, before and after #22 (incremental encoding).

    python scripts/bench_stream.py lecture.wav                       # both ways, PyTorch decoder
    python scripts/bench_stream.py lecture.wav --decoder mlx         # Apple Silicon
    python scripts/bench_stream.py lecture.wav --only new            # skip the slow old way on long files

For each way it prints the seconds of audio heard, the time the step took, and the committed text every 5 s, then the final
transcript and whether the step time grows.  The old way re-encodes all audio so far and rewrites the whole partial at every step.
"""
import argparse, time
import numpy as np
from blackbear_ice.api import CHUNK_SECONDS, BlackBearASR, load_audio


def run(asr, wave, incremental, language):
    times, events, t = [], [], time.perf_counter()
    for ev in asr.stream(wave, sample_rate=16000, language=language, incremental=incremental):
        now = time.perf_counter(); times.append(now - t); t = now; events.append(ev)
    return times, events


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('audio'); ap.add_argument('--model', default='OpenFormosa/blackbear-asr')
    ap.add_argument('--language', default='zh'); ap.add_argument('--device'); ap.add_argument('--decoder', choices=['torch', 'mlx'], default='torch')
    ap.add_argument('--only', choices=['both', 'new', 'old'], default='both')
    a = ap.parse_args()
    asr = BlackBearASR.from_pretrained(a.model, device=a.device, decoder=a.decoder)
    wave = load_audio(a.audio)
    print(f'{len(wave) / 16000:.1f} s of audio; one step = {CHUNK_SECONDS * 1000:.0f} ms of audio')
    ways = {'both': [True, False], 'new': [True], 'old': [False]}[a.only]
    for incremental in ways:
        name = 'incremental (#22)' if incremental else 'old (re-encode)'
        times, events = run(asr, wave, incremental, a.language)
        print(f'\n== {name}')
        every = max(1, round(5 / CHUNK_SECONDS))
        for i, (dt, ev) in enumerate(zip(times[:-1], events[:-1]), 1):
            if i % every == 0: print(f'{i * CHUNK_SECONDS:6.1f} s  step {dt * 1000:6.0f} ms  committed: {ev["committed"][-30:]}')
        steps = np.array(times[:-1]); n = len(steps)
        if n >= 4:
            q = n // 4; print(f'median step: first quarter {np.median(steps[:q]) * 1000:.0f} ms, last quarter {np.median(steps[-q:]) * 1000:.0f} ms')
        print(f'real-time factor of the steps: {steps.sum() / (n * CHUNK_SECONDS):.2f} (below 1 keeps up with live audio)')
        print(f'final ({times[-1]:.1f} s after the input ended): {events[-1]["final"]}')


if __name__ == '__main__':
    main()
