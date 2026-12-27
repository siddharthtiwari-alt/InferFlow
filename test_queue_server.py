import asyncio
from contextlib import nullcontext
import json
import unittest
from fastapi import HTTPException
import httpx
from queue_server import Scheduler, Query, messages, create_app


class Fake:
    def generate(self,q,n,emit):
        if q=='fail':
            raise RuntimeError('private detail')
        emit(q)
        emit('!')
        return dict(input_tokens=3,output_tokens=2,stop='eos',ttft_ms=1)


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_fifo_and_full(self):
        s = Scheduler(Fake(),capacity=2)
        jobs = [s.submit(Query(prompt=q)) for q in ['first','second']]
        with self.assertRaises(HTTPException) as exc:
            s.submit(Query(prompt='third'))
        self.assertEqual(exc.exception.status_code,429)
        self.assertEqual(s.rejected,1)
        w = asyncio.create_task(s.work())
        try:
            await asyncio.wait_for(s.pending.join(),3)
            self.assertEqual([r['id'] for r in reversed(s.recent)],[j.id for j in jobs])
            for j in jobs:
                trace = [e async for e in messages(j)]
                self.assertEqual([e['event'] for e in trace],['accepted','start','token','token','done'])
                self.assertEqual(trace[2]['text'],j.query.prompt)
                self.assertAlmostEqual(j.result['wait_ms']+j.result['service_ms'],j.result['total_ms'])
        finally:
            w.cancel()
            await asyncio.gather(w,return_exceptions=True)


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app = create_app(lambda:nullcontext(Fake()))
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),base_url='http://127.0.0.1'))

    async def test_stream(self):
        response = await self.client.post('/stream',json={'prompt':'hello'})
        events = [json.loads(line) for line in response.iter_lines()]
        self.assertEqual(events[-1]['id'],response.headers['x-request-id'])
        self.assertEqual(events[-1]['event'],'done')
        self.assertEqual(''.join(e.get('text','') for e in events),'hello!')

    async def test_validation(self):
        for q in [dict(prompt='  '),dict(prompt='x',limit=0),dict(prompt='<|im_start|>')]:
            self.assertEqual((await self.client.post('/generate',json=q)).status_code,422)

    async def test_recovery(self):
        failure = await self.client.post('/generate',json={'prompt':'fail'})
        self.assertEqual(failure.status_code,502)
        self.assertNotIn('private detail',failure.text)
        r = await self.client.post('/generate',json={'prompt':'sensitive question'})
        self.assertEqual(r.json()['text'],'sensitive question!')
        status = await self.client.get('/status')
        self.assertNotIn('sensitive question',status.text)
        self.assertEqual(status.json()['failed'],1)
        self.assertEqual(status.json()['completed'],1)


class RecordingTests(unittest.TestCase):
    def test_measured_requests(self):
        from engine import ROOT
        data = json.loads((ROOT/'data/queue_server-results.json').read_text(encoding='utf8'))
        rows = [r for t in data['trials'].values() for r in t['rows']]
        self.assertEqual(len(set(r['id'] for r in rows)),15)
        for row in rows:
            self.assertEqual(row['output_tokens'],32)
            self.assertLessEqual(row['client_visible_ms'],row['client_ms'])
            self.assertAlmostEqual(row['total_ms'],row['wait_ms']+row['service_ms'])
        self.assertEqual([r['size'] for r in data['trials']['Long last']['rows']],['Short','Short','Long'])
