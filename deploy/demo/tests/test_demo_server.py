"""Queue, limits and WebSocket flow of the demo server, with the model replaced by a stub (BB_FAKE=1).

    BB_FAKE=1 BB_WORKERS=2 python -m uvicorn server:app --app-dir deploy/demo --port 8765 &
    BB_DEMO_URL=http://127.0.0.1:8765 pytest deploy/demo/tests
"""
import asyncio
import json
import os

import httpx
import numpy as np
import pytest

URL = os.environ.get('BB_DEMO_URL', '')
pytestmark = pytest.mark.skipif(not URL, reason='set BB_DEMO_URL to a running demo server with BB_FAKE=1')


def pcm(seconds: float) -> bytes:
    return (np.sin(np.arange(int(seconds * 16000)) / 20) * 3000).astype(np.int16).tobytes()


def body(audio: bytes, **settings) -> bytes:
    """The request body the web page sends: 4-byte little-endian length, JSON settings, raw PCM."""
    meta = json.dumps({'mode': 'transcribe', 'language': 'zh', **settings}).encode()
    return len(meta).to_bytes(4, 'little') + meta + audio


async def submit(c, ip, seconds=3., **settings):
    return await c.post(URL + '/api/jobs', content=body(pcm(seconds), **settings),
                        headers={'CF-Connecting-IP': ip, 'Content-Type': 'application/octet-stream'})


async def wait_done(c, job_id, timeout=60):
    for _ in range(timeout * 5):
        r = (await c.get(URL + f'/api/jobs/{job_id}')).json()
        if r['status'] in ('done', 'error', 'cancelled'):
            return r
        await asyncio.sleep(.2)
    raise TimeoutError(job_id)


def test_queue_serves_everyone_in_order():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            rs = [await submit(c, f'10.0.0.{i}') for i in range(8)]
            assert all(r.status_code == 200 for r in rs), [r.text for r in rs]
            first = [r.json() for r in rs]
            queued = [j['position'] for j in first if j['status'] == 'queued']
            assert queued == sorted(queued) and queued[0] == 1          # later visitors wait behind earlier ones
            done = await asyncio.gather(*(wait_done(c, j['id']) for j in first))
            assert all(d['status'] == 'done' and d['text'] for d in done)
    asyncio.run(run())


def test_limits():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            a = await submit(c, '10.1.0.1', seconds=5)
            b = await submit(c, '10.1.0.1')                               # same visitor, first job not finished
            assert a.status_code == 200 and b.status_code == 429
            assert (await submit(c, '10.1.0.2', seconds=75)).status_code == 413
            assert (await submit(c, '10.1.0.3', seconds=.1)).status_code == 400
            assert (await submit(c, '10.1.0.4', mode='ask')).status_code == 400      # a question is required
            assert (await submit(c, '10.1.0.5', language='xx')).status_code == 400
            bad = await c.post(URL + '/api/jobs', content=b'\xff\xff\xff\x7f' + pcm(2), headers={'CF-Connecting-IP': '10.1.0.6'})
            assert bad.status_code == 400                                 # settings length larger than the body
            big = await c.post(URL + '/api/jobs', content=body(pcm(1)) + b'\0' * 3_000_000, headers={'CF-Connecting-IP': '10.1.0.7'})
            assert big.status_code == 413                                 # stopped by the size cap
            await wait_done(c, a.json()['id'])
    asyncio.run(run())


def test_websocket_pushes_status_and_cancel_frees_the_place():
    import websockets

    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            jobs = [(await submit(c, f'10.2.0.{i}', seconds=20)).json() for i in range(5)]
            last = jobs[-1]
            ws_url = URL.replace('http', 'ws') + f'/api/jobs/{last["id"]}/ws'
            async with websockets.connect(ws_url) as ws:
                m = json.loads(await ws.recv())
                assert m['type'] == 'status' and m['status'] == 'queued' and m['position'] >= 1
                await ws.send('cancel')
                while m.get('status') != 'cancelled':
                    m = json.loads(await ws.recv())
            for j in jobs[:-1]:
                await wait_done(c, j['id'])
    asyncio.run(run())


def test_metrics_count_finished_jobs():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            before = dict(l.split() for l in (await c.get(URL + '/metrics')).text.splitlines())
            r = await submit(c, '10.3.0.1', seconds=2)
            assert (await wait_done(c, r.json()['id']))['status'] == 'done'
            after = dict(l.split() for l in (await c.get(URL + '/metrics')).text.splitlines())
            assert int(after['blackbear_demo_jobs_done_total']) == int(before['blackbear_demo_jobs_done_total']) + 1
            assert float(after['blackbear_demo_audio_seconds_total']) >= float(before['blackbear_demo_audio_seconds_total']) + 2
    asyncio.run(run())
