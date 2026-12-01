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


# ------------------------------------------------------------------------------------------------ corrections
# Start the server with a stand-in for the Hugging Face Hub (tests/mock_hub.py) to run these:
#   python3 deploy/demo/tests/mock_hub.py 8790 &
#   HF_ENDPOINT=http://127.0.0.1:8790 BB_FEEDBACK=1 BB_FEEDBACK_REPO=OpenFormosa/test BB_FEEDBACK_TOKEN=x BB_FEEDBACK_FLUSH=1 \
#     BB_FAKE=1 BB_WORKERS=2 python -m uvicorn server:app --app-dir deploy/demo --port 8765 &
#   BB_DEMO_URL=http://127.0.0.1:8765 BB_MOCK_HUB_URL=http://127.0.0.1:8790 pytest deploy/demo/tests
HUB = os.environ.get('BB_MOCK_HUB_URL', '')
needs_hub = pytest.mark.skipif(not HUB, reason='set BB_MOCK_HUB_URL and start the server against tests/mock_hub.py')


async def fix(c, job_id, text, audio=b'', ip='10.9.0.1', claim_audio=None):
    meta = json.dumps({'job': job_id, 'text': text, 'audio': bool(audio) if claim_audio is None else claim_audio}).encode()
    return await c.post(URL + '/api/feedback', content=len(meta).to_bytes(4, 'little') + meta + audio,
                        headers={'CF-Connecting-IP': ip, 'Content-Type': 'application/octet-stream'})


async def metric(c, name: str) -> float:
    return next(float(x.split()[1]) for x in (await c.get(URL + '/metrics')).text.splitlines() if x.startswith(name + ' '))


async def hub_files(c, want: int, timeout=20) -> dict:
    import base64
    for _ in range(timeout * 5):
        files = (await c.get(HUB + '/_mock/files')).json()['files']
        if len(files) >= want:
            return {p: base64.b64decode(d) for p, d in files.items()}
        await asyncio.sleep(.2)
    raise TimeoutError(f'hub has {len(files)} files, wanted {want}')


@needs_hub
def test_corrections_reach_the_dataset_without_visitor_ip():
    import io
    import re
    import wave

    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            assert (await c.get(URL + '/api/config')).json()['feedback'] is True
            before = len((await c.get(HUB + '/_mock/files')).json()['files'])
            a = (await submit(c, '10.9.0.1', seconds=3.)).json()
            a = await wait_done(c, a['id'])
            assert (await fix(c, a['id'], a['text'])).status_code == 400                     # nothing corrected
            assert (await fix(c, a['id'], '對的字', claim_audio=True)).status_code == 400     # says audio, sends none
            assert (await fix(c, a['id'], '對的字', audio=pcm(2.))).status_code == 400        # not this job's recording
            assert (await fix(c, 'no-such-job', '對的字')).status_code == 404
            r = await fix(c, a['id'], '對的字')
            assert r.status_code == 200 and re.fullmatch(r'[0-9A-F]{4}-[0-9A-F]{4}', r.json()['code']), r.text
            assert (await fix(c, a['id'], '再改一次')).status_code == 409                      # one correction per job

            b = (await submit(c, '10.9.0.2', seconds=3.)).json()
            b = await wait_done(c, b['id'])
            rb = await fix(c, b['id'], '有錄音的修正', audio=pcm(3.), ip='10.9.0.2')        # same PCM the page sent
            assert rb.status_code == 200, rb.text

            ask = (await submit(c, '10.9.0.3', mode='ask', question='有沒有提到明天？')).json()
            ask = await wait_done(c, ask['id'])
            assert (await fix(c, ask['id'], '對的字', ip='10.9.0.3')).status_code == 404      # answers are not transcripts

            files = await hub_files(c, before + 3)
            ja = next(json.loads(d) for p, d in files.items() if p.endswith(r.json()['code'] + '.json'))
            jb = next(json.loads(d) for p, d in files.items() if p.endswith(rb.json()['code'] + '.json'))
            assert ja['corrected_text'] == '對的字' and ja['audio'] is None
            assert jb['audio'] == rb.json()['code'] + '.wav' and jb['consent'] and jb['audio_seconds'] == 3.0
            for rec in (ja, jb):
                assert not any('10.9.0' in str(v) for v in rec.values())                     # no IP in the record
                assert set(rec) == {'id', 'time', 'model', 'language', 'corrected_text', 'audio', 'audio_seconds', 'consent'}
            wav = next(d for p, d in files.items() if p.endswith(jb['audio']))
            with wave.open(io.BytesIO(wav)) as w:
                assert w.getframerate() == 16000 and w.readframes(w.getnframes()) == pcm(3.)
            lfs = set((await c.get(HUB + '/_mock/files')).json()['lfs'])
            assert {p for p in files if ja['id'] in p or jb['id'] in p} <= lfs            # records too, not only audio
    asyncio.run(run())


@needs_hub
def test_failed_upload_is_tried_again():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            before = len((await c.get(HUB + '/_mock/files')).json()['files'])
            await c.post(HUB + '/_mock/fail')
            j = await wait_done(c, (await submit(c, '10.9.1.1')).json()['id'])
            assert (await fix(c, j['id'], '重試的修正', ip='10.9.1.1')).status_code == 200
            await hub_files(c, before + 1)
            assert await metric(c, 'blackbear_demo_correction_upload_errors_total') >= 1
    asyncio.run(run())


@needs_hub
def test_only_the_confirmed_text_is_stored():
    """A phone number the model heard (here via a hotword, which the stub echoes) and the visitor deleted from the
    corrected text must not reach the dataset: neither the original transcript nor the hotwords are stored."""
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            before = len((await c.get(HUB + '/_mock/files')).json()['files'])
            j = await wait_done(c, (await submit(c, '10.9.2.1', hotwords='0912345678, 王小明')).json()['id'])
            assert '0912345678' in j['text']                                   # the transcript does contain it
            r = await fix(c, j['id'], '請打給我', ip='10.9.2.1')
            assert r.status_code == 200, r.text
            files = await hub_files(c, before + 1)
            mine = {p: d for p, d in files.items() if r.json()['code'] in p}
            assert mine and all(b'0912345678' not in d and '王小明'.encode() not in d for d in mine.values())
            rec = json.loads(next(iter(mine.values())))
            assert rec['corrected_text'] == '請打給我' and 'model_text' not in rec and 'hotwords' not in rec
    asyncio.run(run())


@needs_hub
def test_nothing_is_uploaded_unless_records_are_stored_as_lfs():
    """Only an LFS object can be deleted for good when someone withdraws. If the dataset would keep a record as a
    regular git file (say its .gitattributes lost the data/** rule), nothing of the batch may leave the server, not
    even the recording. The corrections wait in memory and go up once the rule is back."""
    dataset_rules = b'*.wav filter=lfs diff=lfs merge=lfs -text\ndata/** filter=lfs diff=lfs merge=lfs -text\n'

    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            j = await wait_done(c, (await submit(c, '10.9.3.1', seconds=2.)).json()['id'])
            errors = await metric(c, 'blackbear_demo_correction_upload_errors_total')
            await c.post(HUB + '/_mock/gitattributes', content=b'*.wav filter=lfs diff=lfs merge=lfs -text\n')
            try:
                hub = (await c.get(HUB + '/_mock/files')).json()
                r = await fix(c, j['id'], '要存成 LFS 的修正', audio=pcm(2.), ip='10.9.3.1')
                assert r.status_code == 200, r.text
                for _ in range(100):                                    # the server flushes every second in tests
                    if await metric(c, 'blackbear_demo_correction_upload_errors_total') > errors:
                        break
                    await asyncio.sleep(.2)
                else:
                    raise TimeoutError('no upload was tried')
                now = (await c.get(HUB + '/_mock/files')).json()
                assert now['commits'] == hub['commits'] and now['lfs_objects'] == hub['lfs_objects']   # nothing went up
            finally:
                await c.post(HUB + '/_mock/gitattributes', content=dataset_rules)
            files = await hub_files(c, len(hub['files']) + 2)
            mine = {p for p in files if r.json()['code'] in p}
            assert len(mine) == 2 and mine <= set((await c.get(HUB + '/_mock/files')).json()['lfs'])
    asyncio.run(run())
