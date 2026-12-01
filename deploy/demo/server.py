"""BlackBear-ASR public demo server.

One GPU, many visitors. The server keeps a fair queue in memory, feeds it to several model processes on the same
GPU, and pushes queue position and results to each browser over a WebSocket.

    uvicorn server:app --app-dir deploy/demo --host 127.0.0.1 --port 8000

It listens on 127.0.0.1 only. Visitors reach it through a Cloudflare Tunnel (see deploy/demo/README.md), so
Cloudflare's WAF, rate limiting and Turnstile sit in front of it.

Every setting is an environment variable (see deploy/demo/demo.env.example). BB_FAKE=1 swaps the model for a stub
so the queue, limits and web page can be tested on a machine without a GPU.
"""
from __future__ import annotations

import os
import sys

# After start-up the server must not write anything to disk (tests/no_disk_writes.py checks it). Two libraries would:
sys.dont_write_bytecode = True                          # Python, a .pyc for any module imported later
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')  # huggingface_hub, a cached agent registry in HF_HOME

import logging

# Visitor IP addresses stay in memory, for the rate limits only. uvicorn would write them to its log, which keep.sh
# keeps on disk: the access log has one line per request, and its INFO lines name the client of every WebSocket.
logging.getLogger('uvicorn.access').disabled = True
logging.getLogger('uvicorn.error').setLevel(logging.WARNING)

import asyncio
import hashlib
import io
import json
import math
import multiprocessing as mp
import queue
import secrets
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from starlette.requests import ClientDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

import feedback_store

SAMPLE_RATE = 16000
HERE = Path(__file__).resolve().parent

# The GPU stack caches kernels it compiles at run time as files (~/.nv/ComputeCache, ~/.cache/torch/kernels).
# Those files hold no audio, but the demo promises that the server opens no file for writing while it serves
# requests, and tests/no_disk_writes.py checks exactly that. Keep compiled kernels in memory instead. The model
# processes are spawned after this line, so they inherit both settings.
os.environ.setdefault('CUDA_CACHE_DISABLE', '1')
os.environ.setdefault('USE_PYTORCH_KERNEL_CACHE', '0')


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip()


@dataclass
class Settings:
    model: str = _env('BB_MODEL', 'OpenFormosa/blackbear-asr')
    workers: int = int(_env('BB_WORKERS', '3'))              # model processes on the one GPU (about 5.4 GB each at peak)
    max_seconds: float = float(_env('BB_MAX_SECONDS', '60'))
    queue_max: int = int(_env('BB_QUEUE_MAX', '40'))          # waiting jobs, all visitors together
    ip_active: int = int(_env('BB_IP_ACTIVE', '1'))           # waiting or running jobs per visitor
    ip_per_hour: int = int(_env('BB_IP_PER_HOUR', '30'))
    turnstile_secret: str = _env('BB_TURNSTILE_SECRET', '')
    turnstile_sitekey: str = _env('BB_TURNSTILE_SITEKEY', '')
    allowed_origins: list[str] = field(default_factory=lambda: [o for o in _env(
        'BB_ALLOWED_ORIGINS', 'https://openformosa.com,https://voidful-blackbear-asr-demo.static.hf.space').split(',') if o])
    trust_cf: bool = _env('BB_TRUST_CF', '1') == '1'          # take the visitor IP from CF-Connecting-IP (only behind the tunnel)
    ga_id: str = _env('BB_GA_ID', '')
    # Corrections from visitors go to this private Hugging Face dataset. Off unless BB_FEEDBACK=1 AND repo AND token
    # are set, so pasting a token alone never switches it on. Off = the page only links to a GitHub issue.
    feedback_on: bool = _env('BB_FEEDBACK', '0') == '1'
    feedback_repo: str = _env('BB_FEEDBACK_REPO', '')
    feedback_token: str = _env('BB_FEEDBACK_TOKEN', '')        # fine-grained token: write access to that dataset only
    feedback_per_hour: int = int(_env('BB_FEEDBACK_PER_HOUR', '20'))
    feedback_flush: float = float(_env('BB_FEEDBACK_FLUSH', '30'))   # seconds between uploads
    result_ttl: float = 600.
    fake: bool = _env('BB_FAKE', '0') == '1'
    job_timeout: float = float(_env('BB_JOB_TIMEOUT', '120'))


S = Settings()
LANGUAGES = {'zh', 'nan', 'auto'}
MODES = {'transcribe', 'ask'}


# ---------------------------------------------------------------------------------------------- model processes
def _die_with_parent() -> None:
    """Linux: end this model process when the server process dies, so a restart never leaves GPU memory held."""
    try:
        import ctypes
        import signal
        ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGKILL))       # PR_SET_PDEATHSIG
        if os.getppid() == 1:                                                  # the parent was already gone
            os._exit(0)
    except Exception:
        pass


def worker_main(idx: int, tasks, results, model: str, fake: bool) -> None:
    """One model copy. Reads (job_id, mode, pcm_bytes, params) and answers ('done' | 'error', idx, job_id, text, seconds)."""
    _die_with_parent()
    if fake:
        asr = None
    else:
        import torch
        from blackbear_ice.api import BlackBearASR
        asr = BlackBearASR.from_pretrained(model, device='cuda', token=os.environ.get('HF_TOKEN') or None)
        torch.set_grad_enabled(False)
    results.put(('ready', idx, None, None, 0.))
    while True:
        item = tasks.get()
        if item is None:
            return
        job_id, mode, pcm, params = item
        t0 = time.monotonic()
        try:
            wav = np.frombuffer(pcm, dtype=np.int16)
            if asr is None:
                time.sleep(float(params.get('fake_delay', 0.4 + len(wav) / SAMPLE_RATE * 0.05)))
                text = f'（測試模式）{mode}，{len(wav) / SAMPLE_RATE:.1f} 秒，語言 {params.get("language")}'
                if params.get('hotwords'):          # echo them, so tests can check they never reach a stored record
                    text += '，' + '、'.join(params['hotwords'])
            elif mode == 'ask':
                text = asr.ask(wav, params['question'], sample_rate=SAMPLE_RATE)
            else:
                text = asr.transcribe(wav, sample_rate=SAMPLE_RATE, language=params['language'],
                                      hotwords=params.get('hotwords') or None)
            results.put(('done', idx, job_id, text, time.monotonic() - t0))
        except Exception as e:  # keep the process alive; one bad request must not take a model copy down
            if asr is not None:
                import torch
                torch.cuda.empty_cache()
            results.put(('error', idx, job_id, f'{type(e).__name__}', time.monotonic() - t0))


@dataclass
class Job:
    id: str
    ip: str
    mode: str
    pcm: bytes
    params: dict
    seconds: float
    created: float = field(default_factory=time.monotonic)
    status: str = 'queued'            # queued | running | done | error | cancelled
    result: str | None = None
    error: str | None = None
    worker: int | None = None
    started: float | None = None
    finished: float | None = None
    pcm_sha: bytes = b''              # fingerprint of the recording, to check audio sent back with a correction
    feedback: str | None = None       # code of the correction sent for this job (one per job)


class Changes:
    """Wake every waiting WebSocket when anything in the queue moves."""

    def __init__(self):
        self._ev = asyncio.Event()

    def notify(self):
        self._ev.set(); self._ev = asyncio.Event()

    async def wait(self, timeout: float) -> None:
        try:
            await asyncio.wait_for(self._ev.wait(), timeout)
        except asyncio.TimeoutError:
            pass


class Engine:
    def __init__(self, s: Settings):
        self.s = s
        self.ctx = mp.get_context('spawn')
        self.results = self.ctx.Queue()
        self.tasks: list = []
        self.procs: list = []
        self.ready: set[int] = set()
        self.idle: set[int] = set()
        self.running: dict[int, Job] = {}
        self.pending: deque[Job] = deque()
        self.jobs: dict[str, Job] = {}
        self.ip_hits: dict[str, deque[float]] = {}
        self.sec_per_job = 3.0          # moving average, used for the waiting-time estimate
        self.counts = {'done': 0, 'error': 0, 'audio_seconds': 0.0}   # since start, for /metrics
        self.changes: Changes | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self._stop = threading.Event()

    # -------------------------------------------------- lifecycle
    def start(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop; self.changes = Changes()
        for i in range(self.s.workers):
            self.tasks.append(self.ctx.Queue()); self.procs.append(None); self._spawn(i)
        threading.Thread(target=self._read_results, daemon=True).start()

    def _spawn(self, i: int):
        p = self.ctx.Process(target=worker_main, args=(i, self.tasks[i], self.results, self.s.model, self.s.fake), daemon=True)
        p.start(); self.procs[i] = p

    def stop(self):
        self._stop.set()
        for q in self.tasks:
            q.put(None)
        for p in self.procs:
            if p is not None: p.join(timeout=5)

    def _read_results(self):
        while not self._stop.is_set():
            try:
                msg = self.results.get(timeout=1)
            except queue.Empty:
                continue
            self.loop.call_soon_threadsafe(self._on_result, msg)

    def _on_result(self, msg):
        kind, idx, job_id, text, secs = msg
        if kind == 'ready':
            self.ready.add(idx); self.idle.add(idx)
        else:
            job = self.running.pop(idx, None)
            self.idle.add(idx)
            if job is not None and job.id == job_id:
                job.finished = time.monotonic()
                if kind == 'done':
                    job.status, job.result = 'done', text
                    self.sec_per_job = 0.8 * self.sec_per_job + 0.2 * secs
                    self.counts['done'] += 1; self.counts['audio_seconds'] += job.seconds
                else:
                    job.status, job.error = 'error', '辨識時發生錯誤，請再試一次。'
                    self.counts['error'] += 1
                job.pcm = b''
        self._dispatch()

    async def watchdog(self):
        """Restart a model process that died or hangs; its job is reported as failed."""
        while True:
            await asyncio.sleep(5)
            now = time.monotonic()
            for i, p in enumerate(self.procs):
                job = self.running.get(i)
                hung = job is not None and job.started is not None and now - job.started > self.s.job_timeout
                if (p is not None and not p.is_alive()) or hung:
                    if hung: p.kill()
                    self.ready.discard(i); self.idle.discard(i)
                    if job is not None:
                        self.running.pop(i, None)
                        job.status, job.error, job.finished, job.pcm = 'error', '這次辨識逾時，請再試一次。', now, b''
                    self.tasks[i] = self.ctx.Queue(); self._spawn(i)
                    self.changes.notify()
            for jid in [j for j, job in self.jobs.items() if job.finished and now - job.finished > self.s.result_ttl]:
                self.jobs.pop(jid, None)
            for jid in [j for j, job in self.jobs.items() if job.status == 'queued' and now - job.created > 900]:
                self.cancel(jid)

    # -------------------------------------------------- queue
    def _dispatch(self):
        while self.pending and self.idle:
            job = self.pending.popleft()
            if job.status != 'queued':
                continue
            i = min(self.idle); self.idle.discard(i)
            job.status, job.worker, job.started = 'running', i, time.monotonic()
            self.running[i] = job
            pcm, job.pcm = job.pcm, b''                      # the model process gets the audio; we keep no copy
            self.tasks[i].put((job.id, job.mode, pcm, job.params))
        self.changes.notify()

    def admit(self, ip: str) -> str | None:
        """None when the visitor may submit, else the reason shown to them."""
        now = time.time()
        hits = self.ip_hits.setdefault(ip, deque())
        while hits and now - hits[0] > 3600:
            hits.popleft()
        if len(hits) >= self.s.ip_per_hour:
            return '這一小時的試用次數已用完，請稍後再來。'
        active = sum(1 for j in self.jobs.values() if j.ip == ip and j.status in ('queued', 'running'))
        if active >= self.s.ip_active:
            return '你已經有一段聲音在處理中，請等它完成。'
        if sum(1 for j in self.pending if j.status == 'queued') >= self.s.queue_max:
            return '現在人太多，排隊已滿，請過幾分鐘再試。'
        return None

    def submit(self, job: Job):
        self.ip_hits.setdefault(job.ip, deque()).append(time.time())
        self.jobs[job.id] = job; self.pending.append(job)
        self._dispatch()

    def cancel(self, job_id: str):
        job = self.jobs.get(job_id)
        if job is not None and job.status == 'queued':
            job.status, job.finished, job.pcm = 'cancelled', time.monotonic(), b''
            self.changes.notify()

    def position(self, job: Job) -> int:
        n = 0
        for j in self.pending:
            if j.status != 'queued':
                continue
            n += 1
            if j is job:
                return n
        return 0

    def snapshot(self, job: Job) -> dict:
        d = {'type': 'status', 'id': job.id, 'status': job.status}
        if job.status == 'queued':
            pos = self.position(job); lanes = max(1, len(self.ready))
            d.update(position=pos, eta=round(math.ceil(pos / lanes) * self.sec_per_job + self.sec_per_job))
        elif job.status == 'running':
            d.update(eta=round(max(1., self.sec_per_job - (time.monotonic() - (job.started or time.monotonic())))))
        elif job.status == 'done':
            d.update(text=job.result, seconds=round((job.finished or 0) - (job.started or 0), 2))
        elif job.status == 'error':
            d.update(message=job.error)
        return d

    def status(self) -> dict:
        waiting = sum(1 for j in self.pending if j.status == 'queued'); lanes = max(1, len(self.ready))
        return {'ready': len(self.ready), 'workers': self.s.workers, 'waiting': waiting, 'running': len(self.running),
                'eta': round(math.ceil(waiting / lanes) * self.sec_per_job + self.sec_per_job), 'max_seconds': self.s.max_seconds}


# ---------------------------------------------------------------------------------------------- corrections
CONSENT_VERSION = '2026-12-01b'      # date of the consent text next to the audio checkbox in web/index.html
MAX_FIX_CHARS = 1000


def model_label(model: str) -> str:
    """The Hub id for the records, never a local path of this host."""
    return model if model.count('/') == 1 and not model.startswith(('/', '.')) else 'OpenFormosa/blackbear-asr'


def wav_bytes(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SAMPLE_RATE); w.writeframes(pcm)
    return buf.getvalue()


class FeedbackSink:
    """Corrections wait in memory and go to a private Hugging Face dataset, one commit every few seconds.

    Every file is built in memory; feedback_store.commit() uploads it from memory, and only as an LFS object, so a
    withdrawal can delete it for good. No IP address or other identifier of the visitor goes into a record; the IP is
    only used for the hourly limit, in memory.
    """
    MAX_PENDING = 64 * 2 ** 20      # bytes waiting for upload (about 30 one-minute recordings)

    def __init__(self, repo: str, token: str, per_hour: int):
        self.repo, self.token, self.per_hour = repo, token, per_hour
        self.pending: list[tuple[str, bytes]] = []
        self.hits: dict[str, deque[float]] = {}
        self.counts = {'received': 0, 'with_audio': 0, 'uploaded': 0, 'upload_errors': 0}

    def admit(self, ip: str, size: int) -> str | None:
        now = time.time()
        hits = self.hits.setdefault(ip, deque())
        while hits and now - hits[0] > 3600:
            hits.popleft()
        if len(hits) >= self.per_hour:
            return '這一小時送出的修正太多了，請稍後再來。'
        if sum(len(d) for _, d in self.pending) + size > self.MAX_PENDING:
            return '現在送修正的人太多，請過幾分鐘再試。'
        return None

    def add(self, ip: str, files: list[tuple[str, bytes]], with_audio: bool):
        self.hits.setdefault(ip, deque()).append(time.time())
        self.pending.extend(files)
        self.counts['received'] += 1; self.counts['with_audio'] += with_audio

    async def run(self, every: float):
        while True:
            await asyncio.sleep(every)
            await self.flush()

    async def flush(self):
        if not self.pending:
            return
        batch, self.pending = self.pending, []
        try:
            await asyncio.to_thread(self._commit, batch)
            self.counts['uploaded'] += sum(p.endswith('.json') for p, _ in batch)
        except Exception as e:      # keep them and try again next round; the log gets no content
            self.counts['upload_errors'] += 1
            self.pending[:0] = batch
            print(f'feedback upload failed: {type(e).__name__}; {len(batch)} files kept for the next try', flush=True)

    def _commit(self, batch: list[tuple[str, bytes]]):
        n = sum(p.endswith('.json') for p, _ in batch)
        feedback_store.commit(self.repo, self.token, batch, f'Add {n} correction(s) from the online demo')


# ---------------------------------------------------------------------------------------------- HTTP
engine = Engine(S)
feedback = (FeedbackSink(S.feedback_repo, S.feedback_token, S.feedback_per_hour)
            if S.feedback_on and S.feedback_repo and S.feedback_token else None)
app = FastAPI(title='BlackBear-ASR demo', docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(CORSMiddleware, allow_origins=S.allowed_origins, allow_methods=['GET', 'POST'], allow_headers=['*'])

MAX_PCM = int(S.max_seconds * SAMPLE_RATE * 2 * 1.02)      # 16-bit mono at 16 kHz, with a little slack
MAX_META = 16 * 1024
MAX_BODY = 4 + MAX_META + MAX_PCM


@app.on_event('startup')
async def _startup():
    engine.start(asyncio.get_running_loop())
    asyncio.create_task(engine.watchdog())
    if feedback is not None:
        asyncio.create_task(feedback.run(S.feedback_flush))


@app.on_event('shutdown')
async def _shutdown():
    if feedback is not None:        # keep.sh waits 10 s before it kills us
        try:
            await asyncio.wait_for(feedback.flush(), 8)
        except Exception:
            pass
    engine.stop()


@app.middleware('http')
async def _limits(request: Request, call_next):
    cl = request.headers.get('content-length')
    if cl is not None and cl.isdigit() and int(cl) > MAX_BODY:
        return JSONResponse({'detail': '檔案太大。'}, status_code=413)
    resp = await call_next(request)
    resp.headers['X-Content-Type-Options'] = 'nosniff'
    resp.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    resp.headers['Permissions-Policy'] = 'microphone=(self)'
    return resp


def client_ip(headers, fallback: str) -> str:
    if S.trust_cf and headers.get('cf-connecting-ip'):
        return headers['cf-connecting-ip']
    return fallback


async def verify_turnstile(token: str, ip: str) -> bool:
    if not S.turnstile_secret:
        # No secret: local testing, or Turnstile pre-clearance, where Cloudflare's WAF already checked the
        # clearance cookie before the request reached us (the server listens on 127.0.0.1 behind the tunnel only).
        return True
    if not token:
        return False
    import httpx
    try:
        async with httpx.AsyncClient(timeout=8) as c:
            r = await c.post('https://challenges.cloudflare.com/turnstile/v0/siteverify',
                             data={'secret': S.turnstile_secret, 'response': token, 'remoteip': ip})
        return bool(r.json().get('success'))
    except Exception:
        return False


@app.get('/api/config')
async def config():
    return {'turnstileSiteKey': S.turnstile_sitekey, 'maxSeconds': S.max_seconds, 'gaId': S.ga_id,
            'feedback': feedback is not None}


@app.get('/api/status')
async def status():
    return engine.status()


async def read_body(request: Request, limit: int) -> bytearray:
    """Read the request body into memory and stop as soon as it passes `limit`.

    Why not a multipart form: Starlette spools any uploaded file above 1 MB (about 33 s of audio) to a temporary
    file on disk. Reading the raw body ourselves keeps every byte in memory, and the size cap is enforced while
    reading, so an oversized or endless upload never grows past `limit`.
    """
    cl = request.headers.get('content-length')
    if cl is not None and (not cl.isdigit() or int(cl) > limit):
        raise HTTPException(413, f'一次最多 {int(S.max_seconds)} 秒。')
    buf = bytearray()
    try:
        async for chunk in request.stream():
            if len(buf) + len(chunk) > limit:
                raise HTTPException(413, f'一次最多 {int(S.max_seconds)} 秒。')
            buf += chunk
    except ClientDisconnect:
        raise HTTPException(400, '上傳中斷了，請再試一次。')
    return buf


def split_body(body: bytearray) -> tuple[dict, bytes]:
    """4-byte little-endian length N, N bytes of UTF-8 JSON, then 16 kHz mono int16 PCM (may be empty)."""
    n = int.from_bytes(body[:4], 'little') if len(body) >= 4 else -1
    if not 0 < n <= MAX_META or 4 + n > len(body):
        raise HTTPException(400, '參數不正確。')
    try:
        meta = json.loads(bytes(body[4:4 + n]).decode('utf-8'))
        assert isinstance(meta, dict)
    except Exception:
        raise HTTPException(400, '參數不正確。')
    return meta, bytes(memoryview(body)[4 + n:])


@app.post('/api/jobs')
async def create_job(request: Request):
    """Body: see split_body. Settings: mode (transcribe | ask), language (zh | nan | auto), hotwords, question, turnstile."""
    ip = client_ip(request.headers, request.client.host if request.client else '?')
    body = await read_body(request, MAX_BODY)
    meta, pcm = split_body(body)
    del body
    mode, language = str(meta.get('mode', 'transcribe')), str(meta.get('language', 'auto'))
    if mode not in MODES or language not in LANGUAGES:
        raise HTTPException(400, '參數不正確。')
    if len(pcm) > MAX_PCM or len(pcm) % 2:
        raise HTTPException(413, f'一次最多 {int(S.max_seconds)} 秒。')
    seconds = len(pcm) / 2 / SAMPLE_RATE
    if seconds < 0.3:
        raise HTTPException(400, '聲音太短，請至少錄 1 秒。')
    params: dict = {'language': language}
    if mode == 'ask':
        question = str(meta.get('question', '')).strip()[:100]
        if not question:
            raise HTTPException(400, '請輸入想問的問題。')
        params['question'] = question
    hotwords = str(meta.get('hotwords', ''))
    words = [w.strip()[:20] for w in hotwords.replace('，', ',').replace('、', ',').split(',') if w.strip()][:10]
    if words:
        params['hotwords'] = words
    reason = engine.admit(ip)
    if reason:
        raise HTTPException(429, reason)
    if not await verify_turnstile(str(meta.get('turnstile', '')), ip):
        raise HTTPException(403, '安全驗證沒有通過，請重新整理頁面再試。')
    job = Job(id=secrets.token_urlsafe(12), ip=ip, mode=mode, pcm=pcm, params=params, seconds=seconds,
              pcm_sha=hashlib.sha256(pcm).digest())
    engine.submit(job)
    return engine.snapshot(job)


@app.get('/api/jobs/{job_id}')
async def get_job(job_id: str):
    job = engine.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, '找不到這筆工作，可能已過期。')
    return engine.snapshot(job)


@app.post('/api/jobs/{job_id}/cancel')
async def cancel_job(job_id: str):
    engine.cancel(job_id)
    return {'ok': True}


@app.post('/api/feedback')
async def create_feedback(request: Request):
    """A visitor's correction of a transcript. Body: see split_body. JSON: job (id), text (the right words),
    audio (true only when the visitor ticked the box to share the recording; then the same PCM follows).

    Only what the visitor confirmed is stored: the corrected text they typed (and the recording, if they ticked the
    box). The model's original transcript and the hotwords are NOT stored: a visitor who deletes a phone number from
    the corrected text must be able to trust that it is gone, and the original transcript would still contain it.
    """
    if feedback is None:
        raise HTTPException(404, '這個功能還沒開放。')
    ip = client_ip(request.headers, request.client.host if request.client else '?')
    body = await read_body(request, MAX_BODY)
    meta, pcm = split_body(body)
    del body
    job = engine.jobs.get(str(meta.get('job', '')))
    if job is None or job.status != 'done' or job.mode != 'transcribe':
        raise HTTPException(404, '這筆結果已經過期（只保留 10 分鐘），請再錄一次。')
    if job.feedback:
        raise HTTPException(409, '這段已經送過修正了，謝謝你。')
    text = str(meta.get('text', '')).strip()
    if not text:
        raise HTTPException(400, '請輸入正確的文字。')
    if len(text) > MAX_FIX_CHARS:
        raise HTTPException(400, f'文字太長了，最多 {MAX_FIX_CHARS} 字。')
    if text == (job.result or '').strip():
        raise HTTPException(400, '文字跟辨識結果一樣，改好再送出。')
    with_audio = meta.get('audio') is True
    if with_audio != bool(pcm):
        raise HTTPException(400, '參數不正確。')
    if with_audio and hashlib.sha256(pcm).digest() != job.pcm_sha:
        raise HTTPException(400, '錄音和這筆結果對不上。請取消勾選錄音再送一次。')
    wav = wav_bytes(pcm) if with_audio else b''
    del pcm
    reason = feedback.admit(ip, len(wav))
    if reason:
        raise HTTPException(429, reason)
    h = secrets.token_hex(4).upper(); code = f'{h[:4]}-{h[4:]}'     # visitors quote it to withdraw a correction
    folder = time.strftime('data/%Y-%m', time.gmtime())
    record = {
        'id': code, 'time': time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime()), 'model': model_label(S.model),
        'language': job.params.get('language'), 'corrected_text': text,
        'audio': f'{code}.wav' if with_audio else None, 'audio_seconds': round(job.seconds, 2) if with_audio else None,
        'consent': CONSENT_VERSION if with_audio else None,
    }
    files = [(f'{folder}/{code}.json', json.dumps(record, ensure_ascii=False, indent=1).encode())]
    if with_audio:
        files.append((f'{folder}/{code}.wav', wav))
    feedback.add(ip, files, with_audio)
    job.feedback = code
    return {'code': code}


@app.websocket('/api/jobs/{job_id}/ws')
async def job_ws(ws: WebSocket, job_id: str):
    origin = ws.headers.get('origin')
    if origin and S.allowed_origins and origin not in S.allowed_origins and origin != f'https://{ws.headers.get("host")}':
        await ws.close(code=1008); return
    await ws.accept()
    job = engine.jobs.get(job_id)
    if job is None:
        await ws.send_json({'type': 'status', 'id': job_id, 'status': 'error', 'message': '找不到這筆工作，可能已過期。'})
        await ws.close(); return

    async def read_client():
        try:
            while True:
                msg = await ws.receive_text()
                if msg == 'cancel':
                    engine.cancel(job_id)
        except WebSocketDisconnect:
            engine.cancel(job_id)        # visitor left while waiting: free the place in line
        except Exception:
            pass

    reader = asyncio.create_task(read_client())
    last = None
    try:
        while not reader.done():
            snap = engine.snapshot(job)
            if snap != last:
                await ws.send_json(snap); last = snap
            else:
                await ws.send_json({'type': 'ping'})      # Cloudflare drops idle WebSockets after about 100 s
            if job.status in ('done', 'error', 'cancelled'):
                break
            await engine.changes.wait(20)
    except Exception:
        pass
    finally:
        reader.cancel()
        try:
            await ws.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------------------------- web page
@app.get('/')
async def index():
    return FileResponse(HERE / 'web' / 'index.html', headers={'Cache-Control': 'no-cache'})


@app.get('/metrics')
async def metrics():
    """Counters in the Prometheus text format. The host's monitoring agent polls this path; it is also how we
    count usage for the monthly report to the GPU sponsor. Nothing here identifies a user."""
    st, c = engine.status(), engine.counts
    rows = [('workers_ready', st['ready']), ('jobs_waiting', st['waiting']), ('jobs_running', st['running']),
            ('jobs_done_total', c['done']), ('jobs_failed_total', c['error']),
            ('audio_seconds_total', round(c['audio_seconds'], 1)), ('seconds_per_job', round(engine.sec_per_job, 2))]
    if feedback is not None:
        f = feedback.counts
        rows += [('corrections_total', f['received']), ('corrections_with_audio_total', f['with_audio']),
                 ('corrections_uploaded_total', f['uploaded']), ('correction_upload_errors_total', f['upload_errors'])]
    return Response(''.join(f'blackbear_demo_{k} {v}\n' for k, v in rows), media_type='text/plain; version=0.0.4')


@app.get('/healthz')
async def healthz():
    return Response('ok' if engine.ready else 'starting', status_code=200 if engine.ready else 503)
