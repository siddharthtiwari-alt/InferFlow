import asyncio
import json
import unittest
from unittest.mock import patch
from batching import Batcher,Job,MODES,pick
from engine import ROOT


class BatchTests(unittest.IsolatedAsyncioTestCase):
    def test_budget_and_fifo(self):
        jobs=[Job(c,'q',16,n) for c,n in zip('ABC',[30,100,4])]
        self.assertEqual(pick(jobs,4,100),jobs[:1])
        self.assertEqual(pick(jobs,2,180),jobs[:2])
        self.assertEqual(pick(jobs,0,180),[])

    def test_capacity(self):
        b=Batcher(None,'Budget 4')
        with self.assertRaises(ValueError):
            b.submit(Job('big','q',32,150))
        for i in range(32):
            b.submit(Job(str(i),'q',10,20))
        with self.assertRaises(asyncio.QueueFull):
            b.submit(Job('extra','q',10,20))

    async def test_late_arrival(self):
        b=Batcher(None,'Dynamic 2')
        b.window=1000
        a,z=[Job(c,'q',16,30) for c in 'AZ']
        b.submit(a)
        with patch('batching.generate',return_value=dict(text='ok')):
            running=asyncio.create_task(b.drain())
            await asyncio.sleep(0)
            self.assertEqual(a.started,0)
            b.submit(z)
            await asyncio.wait_for(running,2)
        self.assertEqual(a.result['group'],z.result['group'])

    async def test_timeout_and_failure_release(self):
        b=Batcher(None,'Dynamic 2')
        j=Job('A','q',8,30)
        b.submit(j)
        with patch('batching.generate',side_effect=ValueError):
            await asyncio.wait_for(b.drain(),2)
        self.assertEqual(j.result['error'],'ValueError')
        self.assertFalse(b.active)
        self.assertGreaterEqual(j.started-j.arrived,.013)

    def test_measurements(self):
        runs=json.loads((ROOT/'data/batch_benchmark-results.json').read_text())
        self.assertCountEqual([r['mode'] for r in runs],list(MODES)*2)
        for run in runs:
            rows=run['rows']
            self.assertEqual(len(rows),8)
            self.assertEqual(sum(j['output_tokens'] for j in rows),160)
            for j in rows:
                self.assertEqual(j['cache_tokens'],0)
                self.assertEqual(len(j['gaps_ms']),j['output_tokens']-1)
                active=[a for a in rows if a['offset_ms']<=j['offset_ms']<a['latency_ms']]
                self.assertLessEqual(len(active),MODES[run['mode']][0])
                if run['mode']=='Budget 4':
                    self.assertLessEqual(sum(a['input_tokens']+a['limit'] for a in active),180)
            if run['mode']=='Static 4':
                self.assertGreaterEqual(rows[4]['offset_ms'],max(j['latency_ms'] for j in rows[:4]))
            if run['mode']=='Dynamic 4':
                self.assertLess(rows[4]['offset_ms'],max(j['latency_ms'] for j in rows[:4]))
