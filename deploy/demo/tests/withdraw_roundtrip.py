#!/usr/bin/env python3
"""Check on the real dataset that a withdrawal deletes a correction for good and leaves the others alone.

    python deploy/demo/tests/withdraw_roundtrip.py            # only says what it would do
    python deploy/demo/tests/withdraw_roundtrip.py --yes

It needs a Hugging Face login with write access to the dataset, and
  1. uploads two test corrections with the code the server uses (feedback_store.commit): A with a recording, B text
     only. Their codes start with 0000- and their text says they are test data;
  2. checks that the Hub keeps every file of both as an LFS object;
  3. withdraws A with withdraw.py and expects PASS;
  4. checks that B is still there and unchanged (by its stored hash, without downloading it);
  5. withdraws B and expects PASS.
Nothing is downloaded before a withdrawal, as in real use right after a visitor sends a correction. If withdraw.py
says WAIT, it checks again every 5 minutes for up to --wait minutes and reports how long the copy stayed reachable.
It ends with PASS or FAIL and exits with 1 on FAIL. Test data it uploaded is withdrawn even when a step fails.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import re
import json
import math
import secrets
import subprocess
import sys
import time
import wave
from pathlib import Path

DEMO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DEMO))
import feedback_store  # noqa: E402
from withdraw import REPO  # noqa: E402


def tone(seconds: float = 1.0) -> bytes:
    n = int(seconds * 16000)
    pcm = b''.join(int(3000 * math.sin(i / 20)).to_bytes(2, 'little', signed=True) for i in range(n))
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm)
    return buf.getvalue()


def correction(code: str, with_audio: bool) -> list[tuple[str, bytes]]:
    """The same files the server writes for one correction."""
    folder = time.strftime('data/%Y-%m', time.gmtime())
    record = {'id': code, 'time': time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime()), 'model': 'withdrawal-test',
              'language': 'zh', 'corrected_text': f'撤回測試資料 {code}，電話 0900-000-000 是假的（可刪除）',
              'audio': f'{code}.wav' if with_audio else None, 'audio_seconds': 1.0 if with_audio else None,
              'consent': '2026-12-01b' if with_audio else None}
    files = [(f'{folder}/{code}.json', json.dumps(record, ensure_ascii=False, indent=1).encode())]
    if with_audio:
        files.append((f'{folder}/{code}.wav', tone()))
    return files


def run_withdraw(*args: str) -> tuple[int, str]:
    r = subprocess.run([sys.executable, str(DEMO / 'withdraw.py'), *args], capture_output=True, text=True)
    print('   ', (r.stdout + r.stderr).strip().replace('\n', '\n    '))
    return r.returncode, r.stdout


def withdraw(code: str, repo: str, wait_minutes: int, paths: list[str]) -> bool:
    """True once withdraw.py says PASS, rechecking a WAIT every 5 minutes for up to wait_minutes."""
    rc, out = run_withdraw(code, '--yes', '--repo', repo)
    m = re.search(r'old revision: ([0-9a-f]{40})', out)
    start = time.time()
    while rc == 3 and m and time.time() - start < wait_minutes * 60:
        time.sleep(300)
        print(f'    recheck after {(time.time() - start) / 60:.0f} min:')
        rc, out = run_withdraw(code, '--recheck', m.group(1), '--repo', repo, *(x for p in paths for x in ('--path', p)))
    if rc == 3:
        print(f'    still reachable after {wait_minutes} min')
    return rc == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo', default=REPO)
    ap.add_argument('--yes', action='store_true', help='really upload and withdraw test data')
    ap.add_argument('--wait', type=int, default=60, help='minutes to keep rechecking a WAIT (default 60)')
    a = ap.parse_args()
    from huggingface_hub import HfApi
    api = HfApi()

    hexes = set()
    while len(hexes) < 2:
        hexes.add(secrets.token_hex(2).upper())
    code_a, code_b = (f'0000-{h}' for h in sorted(hexes))
    files_a, files_b = correction(code_a, True), correction(code_b, False)
    print(f'test corrections: {code_a} (text and recording), {code_b} (text only) in {a.repo}')
    if not a.yes:
        print('dry run: add --yes to upload and withdraw them'); return 0

    problems, uploaded = [], []
    try:
        feedback_store.commit(a.repo, None, files_a + files_b, 'Add 2 test corrections for a withdrawal check')
        uploaded = [code_a, code_b]
        print(f'1. uploaded {len(files_a + files_b)} files')
        infos = api.get_paths_info(a.repo, [p for p, _ in files_a + files_b], repo_type='dataset')
        not_lfs = [i.path for i in infos if getattr(i, 'lfs', None) is None]
        print(f'2. stored as LFS: {len(infos) - len(not_lfs)} of {len(infos)}')
        if not_lfs or len(infos) != len(files_a + files_b):
            problems.append(f'not LFS objects: {not_lfs}')
        print(f'3. withdraw {code_a}')
        if withdraw(code_a, a.repo, a.wait, [p for p, _ in files_a]):
            uploaded.remove(code_a)
        else:
            problems.append(f'withdrawing {code_a} did not PASS')
        now = {i.path: i for i in api.get_paths_info(a.repo, [p for p, _ in files_b], repo_type='dataset')}
        kept = all(p in now and now[p].lfs and now[p].lfs['sha256'] == hashlib.sha256(d).hexdigest()
                   for p, d in files_b)
        print(f'4. {code_b} still there and unchanged: {kept}')
        if not kept:
            problems.append(f'{code_b} was changed or removed by withdrawing {code_a}')
    except feedback_store.NotStoredAsLFS as e:
        problems.append(f'upload refused, nothing uploaded: {e}')
    finally:
        for code in list(uploaded):
            print(f'5. withdraw {code}' if code == code_b else f'   clean up: withdraw {code}')
            if withdraw(code, a.repo, a.wait, [p for p, _ in (files_a if code == code_a else files_b)]):
                uploaded.remove(code)
            else:
                problems.append(f'withdrawing {code} did not PASS')
    if problems:
        print('FAIL: ' + '; '.join(problems)); return 1
    print(f'PASS: both test corrections were stored as LFS and withdrawn for good; {code_b} survived the withdrawal of {code_a}.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
