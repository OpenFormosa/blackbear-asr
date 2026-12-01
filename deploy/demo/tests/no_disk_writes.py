#!/usr/bin/env python3
"""Check that recordings never reach the disk.

strace watches every process of the demo server while this script sends a 60-second recording in four ways:
a normal upload, an upload that waits in line and is cancelled, an upload cut off halfway, and an oversized
upload without a length header, and it opens a WebSocket for a job. If any server process opens a file for writing
during that time, the file is listed and the script exits with 1. The server's own log (the file its stdout and stderr
go to) is checked too: it must not get any of the visitor IP addresses the test sends, the way Cloudflare passes them.

With --with-correction it also sends a correction with the recording attached and waits until the server has
uploaded it to the Hugging Face dataset, so the upload path is checked too. On the real host this adds one record
to the dataset; its corrected text says it is a test, so it is easy to find and delete. --start always includes it
and uploads to tests/mock_hub.py instead.

    # on the GPU host (needs root for strace):
    sudo python3 deploy/demo/tests/no_disk_writes.py --pid "$(systemctl show -p MainPID --value blackbear-demo)"
    # on a host without systemd (finds the uvicorn process of server:app itself):
    sudo python3 deploy/demo/tests/no_disk_writes.py --pid auto [--with-correction]
    # anywhere, against a stub model:
    python3 deploy/demo/tests/no_disk_writes.py --start

Only the standard library is used, so it runs with the system Python.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import math
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request

WRITE_FLAGS = ('O_WRONLY', 'O_RDWR', 'O_CREAT', 'O_TMPFILE', 'O_TRUNC', 'O_APPEND')
IGNORE = ('/dev/', '/proc/', '/sys/', '/run/user/')


TEST_IP = re.compile(rb'198\.51\.10\d\.\d+')     # every request of this test comes from 198.51.10x.y


def server_logs(pids: list[int]) -> dict[str, int]:
    """The regular files the server's stdout and stderr go to (keep.sh's log), with their size now.

    The server opened them before the test started, so strace cannot see writes to them; their new content is read
    after the test instead."""
    logs = {}
    for p in pids:
        for fd in (1, 2):
            try:
                path = os.readlink(f'/proc/{p}/fd/{fd}')
            except OSError:
                continue
            if path.startswith('/') and os.path.isfile(path):
                logs[path] = os.path.getsize(path)
    return logs


def read_from(path: str, start: int) -> bytes:
    with open(path, 'rb') as f:
        f.seek(start)
        return f.read()


def pcm(seconds: float) -> bytes:
    n = int(seconds * 16000)
    return b''.join(struct.pack('<h', int(3000 * math.sin(i / 20))) for i in range(n))


def body(audio: bytes, **settings) -> bytes:
    meta = json.dumps({'mode': 'transcribe', 'language': 'zh', **settings}).encode()
    return len(meta).to_bytes(4, 'little') + meta + audio


def request(base: str, method: str, path: str, data: bytes | None = None, ip: str = '198.51.100.1') -> tuple[int, dict]:
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={'CF-Connecting-IP': ip, 'X-Forwarded-For': ip,   # as cloudflared sends them
                                          'Content-Type': 'application/octet-stream'})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            code, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        code, raw = e.code, e.read()
    try:
        return code, json.loads(raw or b'{}')
    except ValueError:
        return code, {'text': raw.decode(errors='replace')}


def wait_final(base: str, job_id: str, timeout: float = 300) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        _, j = request(base, 'GET', f'/api/jobs/{job_id}')
        if j.get('status') in ('done', 'error', 'cancelled'):
            return j
        time.sleep(0.5)
    raise TimeoutError(job_id)


def descendants(pid: int) -> list[int]:
    kids: dict[int, list[int]] = {}
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                ppid = int(open(f'/proc/{d}/stat').read().rsplit(')', 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            kids.setdefault(ppid, []).append(int(d))
    out, todo = [], [pid]
    while todo:
        p = todo.pop(); out.append(p); todo += kids.get(p, [])
    return out


def _is_server(pid: int) -> bool:
    try:
        cmd = open(f'/proc/{pid}/cmdline', 'rb').read().split(b'\0')
    except OSError:
        return False
    return any(c.endswith(b'uvicorn') for c in cmd[:3]) and b'server:app' in cmd


def scenarios(base: str, clip: bytes) -> None:
    lanes = request(base, 'GET', '/api/status')[1].get('workers', 1)
    run = int(time.time()) % 200

    # 1. a normal 60 s upload, all the way to the result
    code, j = request(base, 'POST', '/api/jobs', body(clip), ip=f'198.51.100.{run}')
    assert code == 200, (code, j)
    print('1. full upload ->', wait_final(base, j['id'])['status'])

    # 2. fill every model process, then queue one more and cancel it while it waits
    busy = []
    for k in range(lanes):
        code, j = request(base, 'POST', '/api/jobs', body(clip), ip=f'198.51.101.{(run + k) % 250}')
        assert code == 200, (code, j); busy.append(j['id'])
    code, j = request(base, 'POST', '/api/jobs', body(clip), ip=f'198.51.102.{run}')
    assert code == 200, (code, j)
    print('2. queued upload ->', j['status'], 'position', j.get('position'))
    request(base, 'POST', f'/api/jobs/{j["id"]}/cancel')
    print('   after cancel  ->', wait_final(base, j['id'])['status'])
    for b in busy:
        wait_final(base, b)

    # 3. an upload cut off halfway (the connection drops)
    u = urllib.parse.urlsplit(base); host, port = u.hostname, u.port or 80
    data = body(clip)
    s = socket.create_connection((host, int(port)))
    s.sendall((f'POST /api/jobs HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/octet-stream\r\n'
               f'CF-Connecting-IP: 198.51.103.{run}\r\nX-Forwarded-For: 198.51.103.{run}\r\n'
               f'Content-Length: {len(data)}\r\n\r\n').encode())
    s.sendall(data[:len(data) // 2]); time.sleep(1); s.close()
    print('3. cut-off upload -> connection closed halfway')

    # 4. an oversized upload with no length header (chunked): the server must stop reading at its cap
    c = http.client.HTTPConnection(host, int(port), timeout=30)
    c.putrequest('POST', '/api/jobs'); c.putheader('Transfer-Encoding', 'chunked')
    c.putheader('CF-Connecting-IP', f'198.51.104.{run}'); c.putheader('X-Forwarded-For', f'198.51.104.{run}')
    c.endheaders()
    status = 'connection closed by server'
    try:
        for part in [body(clip)] + [b'\0' * 65536] * 40:
            c.send(b'%x\r\n%s\r\n' % (len(part), part))
        c.send(b'0\r\n\r\n')
        status = c.getresponse().status
    except OSError:
        pass
    print('4. oversized chunked upload ->', status)
    time.sleep(1)
    assert request(base, 'GET', '/healthz')[0] == 200

    # a WebSocket for a job, as the page opens one (uvicorn would log the client's address when it is accepted)
    code, j = request(base, 'POST', '/api/jobs', body(clip[:16000 * 2]), ip=f'198.51.106.{run}')
    s = socket.create_connection((host, int(port)), timeout=30)
    s.sendall((f'GET /api/jobs/{j["id"]}/ws HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
               f'Sec-WebSocket-Key: {base64.b64encode(os.urandom(16)).decode()}\r\nSec-WebSocket-Version: 13\r\n'
               f'CF-Connecting-IP: 198.51.106.{run}\r\nX-Forwarded-For: 198.51.106.{run}\r\n\r\n').encode())
    print('   websocket       ->', s.recv(64).split(b'\r\n')[0].decode(errors='replace')); s.close()
    wait_final(base, j['id'])


def metric(base: str, name: str) -> float:
    with urllib.request.urlopen(base + '/metrics', timeout=10) as r:
        for line in r.read().decode().splitlines():
            if line.startswith(f'blackbear_demo_{name} '):
                return float(line.split()[1])
    return 0.


def correction(base: str, clip: bytes) -> None:
    # 5. a correction with the recording attached, all the way to the upload
    run = int(time.time()) % 200
    assert request(base, 'GET', '/api/config')[1].get('feedback'), 'corrections are not turned on in this server'
    before = metric(base, 'corrections_uploaded_total')
    code, j = request(base, 'POST', '/api/jobs', body(clip), ip=f'198.51.105.{run}')
    assert code == 200, (code, j)
    j = wait_final(base, j['id'])
    meta = json.dumps({'job': j['id'], 'text': '（no_disk_writes 測試資料，可刪除）', 'audio': True}).encode()
    code, r = request(base, 'POST', '/api/feedback', len(meta).to_bytes(4, 'little') + meta + clip, ip=f'198.51.105.{run}')
    assert code == 200, (code, r)
    t0 = time.time()
    while metric(base, 'corrections_uploaded_total') <= before:
        assert time.time() - t0 < 120, 'the correction was not uploaded within 2 minutes'
        time.sleep(1)
    print('5. correction with recording ->', r['code'], 'uploaded')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--pid', help="main PID of a running demo server, or 'auto' to find the uvicorn process of server:app")
    g.add_argument('--start', action='store_true', help='start a stub server (BB_FAKE=1) for the check')
    ap.add_argument('--url', default='http://127.0.0.1:8000')
    ap.add_argument('--seconds', type=float, default=60.)
    ap.add_argument('--with-correction', action='store_true', help='also send a correction with the recording (see above)')
    a = ap.parse_args()

    server = hub = None
    if a.start:
        a.url = 'http://127.0.0.1:8799'; a.with_correction = True
        here = os.path.dirname(os.path.abspath(__file__))
        hub = subprocess.Popen([sys.executable, os.path.join(here, 'mock_hub.py'), '8798'])
        # uvicorn's default logging, into a file like keep.sh does, so the log check below covers server.py itself
        server_log = tempfile.NamedTemporaryFile(prefix='bb-server-', suffix='.log')
        server = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'server:app', '--app-dir', os.path.dirname(here),
                                   '--host', '127.0.0.1', '--port', '8799'], stdout=server_log, stderr=subprocess.STDOUT,
                                  env={**os.environ, 'BB_FAKE': '1', 'BB_WORKERS': '1', 'BB_TRUST_CF': '1',
                                       'HF_ENDPOINT': 'http://127.0.0.1:8798', 'BB_FEEDBACK': '1', 'BB_FEEDBACK_REPO': 'OpenFormosa/test',
                                       'BB_FEEDBACK_TOKEN': 'x', 'BB_FEEDBACK_FLUSH': '2'})
        for _ in range(60):
            try:
                if request(a.url, 'GET', '/api/status')[1].get('ready'):
                    break
            except OSError:
                pass
            time.sleep(0.5)
        a.pid = server.pid

    if a.pid == 'auto':
        found = [int(d) for d in os.listdir('/proc') if d.isdigit() and _is_server(int(d))]
        if len(found) != 1:
            print(f'FAIL: expected one uvicorn server:app process, found {found}; pass --pid'); return 1
        a.pid = found[0]
    pids = descendants(int(a.pid))
    logs = server_logs(pids)
    log = tempfile.NamedTemporaryFile(prefix='bb-strace-', suffix='.log', delete=False).name
    errf = tempfile.TemporaryFile()
    # accept4 is traced only as a positive control: it proves strace really watched the server during the test.
    tracer = subprocess.Popen(['strace', '-f', '-qq', '-e', 'trace=open,openat,openat2,creat,accept,accept4', '-o', log]
                              + [x for p in pids for x in ('-p', str(p))], stderr=errf)
    time.sleep(2)
    errf.seek(0); err = errf.read().decode(errors='replace').strip()
    if tracer.poll() is not None or 'ptrace' in err or 'Operation not permitted' in err:
        print(f'FAIL: strace could not attach to the server processes: {err or "strace exited"}')
        if server is not None: server.terminate()
        if hub is not None: hub.terminate()
        return 1
    print(f'watching {len(pids)} processes: {pids}')
    clip = pcm(a.seconds)
    print(f'test clip: {a.seconds:.0f} s, {len(clip) / 1e6:.2f} MB')
    try:
        scenarios(a.url, clip)
        if a.with_correction:
            correction(a.url, clip)
    finally:
        time.sleep(1)
        tracer.send_signal(signal.SIGINT); tracer.wait(timeout=10)
        if server is not None:
            server.terminate(); server.wait(timeout=10)
        if hub is not None:
            hub.terminate()

    writes, accepts = [], 0
    for line in open(log, errors='replace'):
        if re.search(r'\baccept4?\(', line) and '= -1' not in line:
            accepts += 1
        m = re.search(r'(?:open|openat|openat2|creat)\((?:[^,]*, )?"([^"]*)", ([^,)]*)', line)
        if not m or '= -1' in line:
            continue
        path, flags = m.group(1), m.group(2)
        if (any(f in flags for f in WRITE_FLAGS) or line.split('(')[0].endswith('creat')) and not path.startswith(IGNORE):
            writes.append(line.strip())
    os.unlink(log)
    if accepts == 0:
        print('\nFAIL: strace saw no connections, so it was not watching the server; the result would mean nothing')
        return 1
    if writes:
        print(f'\nFAIL: {len(writes)} file(s) opened for writing:'); print('\n'.join(writes[:20]))
        return 1
    leaks = [path for path, start in logs.items() if TEST_IP.search(read_from(path, start))]
    if leaks:
        print(f'\nFAIL: the server wrote visitor IP addresses to its log: {", ".join(leaks)}')
        return 1
    print(f'\nPASS: no server process opened a file for writing, and its log ({", ".join(logs) or "not a file"}) '
          f'got no visitor IP address')
    return 0


if __name__ == '__main__':
    sys.exit(main())
