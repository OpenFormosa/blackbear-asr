#!/usr/bin/env python3
"""A stand-in for the Hugging Face Hub that accepts dataset commits, for testing corrections without a real token.

    python3 deploy/demo/tests/mock_hub.py 8790 &
    HF_ENDPOINT=http://127.0.0.1:8790 BB_FEEDBACK=1 BB_FEEDBACK_REPO=OpenFormosa/test BB_FEEDBACK_TOKEN=x BB_FAKE=1 uvicorn ...

It answers the four requests huggingface_hub makes for a commit (pre-upload, LFS batch, LFS upload, commit) and keeps
every committed file in memory. GET /_mock/files lists them as {path: base64 content}; POST /_mock/fail makes the
next commit fail once. Only the standard library is used.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FILES: dict[str, bytes] = {}
LFS: dict[str, bytes] = {}
STATE = {'commits': 0, 'fail_next': False}


class Hub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get('Content-Length') or 0))

    def do_GET(self):
        if self.path == '/_mock/files':
            return self._json({'commits': STATE['commits'],
                               'files': {p: base64.b64encode(d).decode() for p, d in FILES.items()}})
        self._json({'error': 'not found'}, 404)

    def do_PUT(self):
        m = re.fullmatch(r'/_lfs/([0-9a-f]{64})', self.path)
        if not m:
            return self._json({'error': 'not found'}, 404)
        data = self._body()
        if hashlib.sha256(data).hexdigest() != m.group(1):
            return self._json({'error': 'sha256 mismatch'}, 400)
        LFS[m.group(1)] = data
        self.send_response(200); self.send_header('Content-Length', '0'); self.end_headers()

    def do_POST(self):
        p = self.path.split('?')[0]
        if p == '/_mock/fail':
            STATE['fail_next'] = True; self._body(); return self._json({'ok': True})
        if re.fullmatch(r'/api/datasets/[^/]+/[^/]+/preupload/[^/]+', p):
            files = json.loads(self._body()).get('files', [])
            return self._json({'files': [{'path': f['path'], 'uploadMode': 'lfs' if f['path'].endswith('.wav') else 'regular',
                                          'shouldIgnore': False, 'oid': None} for f in files]})
        if re.fullmatch(r'/datasets/[^/]+/[^/]+\.git/info/lfs/objects/batch', p):
            objs = json.loads(self._body()).get('objects', [])
            host = self.headers.get('Host')
            return self._json({'transfer': 'basic', 'objects': [
                {'oid': o['oid'], 'size': o['size'],
                 'actions': {'upload': {'href': f'http://{host}/_lfs/{o["oid"]}', 'header': {}}}} for o in objs]})
        if re.fullmatch(r'/api/datasets/[^/]+/[^/]+/commit/[^/]+', p):
            lines = [json.loads(x) for x in self._body().decode().splitlines() if x.strip()]
            if STATE['fail_next']:
                STATE['fail_next'] = False
                return self._json({'error': 'simulated failure'}, 500)
            for ln in lines:
                v = ln.get('value', {})
                if ln.get('key') == 'file':
                    FILES[v['path']] = base64.b64decode(v['content'])
                elif ln.get('key') == 'lfsFile':
                    FILES[v['path']] = LFS[v['oid']]
            STATE['commits'] += 1
            oid = f'{STATE["commits"]:040x}'
            repo = p.split('/api/datasets/')[1].split('/commit/')[0]
            return self._json({'success': True, 'commitOid': oid, 'pullRequestUrl': None,
                               'commitUrl': f'http://{self.headers.get("Host")}/datasets/{repo}/commit/{oid}'})
        self._json({'error': f'mock hub does not know POST {p}'}, 404)


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8790
    ThreadingHTTPServer(('127.0.0.1', port), Hub).serve_forever()
