import asyncio
import unittest
from scheduling import Ticket, select, POLICIES
from simulation import simulate, workload, percentile
from queue_server import Scheduler, Query
from test_queue_server import Fake


class Rules(unittest.TestCase):
    def setUp(self):
        self.jobs = [Ticket(0,32,0,26),Ticket(.1,8,1,458),Ticket(.2,12,2,26)]

    def test_policies(self):
        for name,expected in zip(POLICIES,[0,1,2,2,2,2],strict=True):
            self.assertEqual(select(name,self.jobs,.3)[0],expected)

    def test_age_protection(self):
        self.assertEqual(select('Aging',self.jobs,3)[0],0)
        self.assertEqual(select('Priority',self.jobs,3)[0],2)
        self.assertEqual(select('Adaptive',self.jobs,3),(0,'FIFO'))

    def test_tie(self):
        for p in POLICIES:
            self.assertEqual(select(p,[self.jobs[0]]*3,1)[0],0)

    def test_no_future_or_preemption(self):
        arrivals = [('A',Ticket(0,80,0,10),2,80),('B',Ticket(.1,1,2,10),1,1)]
        for p in POLICIES:
            rows = simulate(p,arrivals)['rows']
            self.assertEqual(rows[0]['label'],'A')
            self.assertAlmostEqual(rows[1]['wait_ms'],1900)

    def test_percentiles(self):
        self.assertEqual(percentile(list(range(1,101)),95),95)
        self.assertEqual(percentile(list(range(1,11)),99),10)

    def test_same_work(self):
        a = workload()
        for p in POLICIES:
            rows = simulate(p,a)['rows']
            self.assertCountEqual([r['label'] for r in rows],range(600))
            self.assertAlmostEqual(sum(r['service_ms'] for r in rows),1000*sum(j[2] for j in a))
            self.assertTrue(all(r['wait_ms']>=0 for r in rows))


class Integration(unittest.IsolatedAsyncioTestCase):
    async def test_priority_queue(self):
        s = Scheduler(Fake(),policy='Priority')
        jobs = [s.submit(Query(prompt='test',priority=n)) for n in [0,2,1]]
        worker = asyncio.create_task(s.work())
        try:
            await asyncio.wait_for(s.pending.join(),3)
            self.assertEqual([j['id'] for j in reversed(s.recent)],[jobs[i].id for i in [1,2,0]])
        finally:
            worker.cancel()
            await asyncio.gather(worker,return_exceptions=True)


class Evidence(unittest.TestCase):
    def test_burst(self):
        from engine import ROOT
        from simulation import normalized
        import json
        d = json.loads((ROOT/'data/policy_benchmark-real.json').read_text(encoding='utf8'))
        self.assertCountEqual([t['policy'] for t in d],list(POLICIES)*2)
        for t in d:
            self.assertCountEqual([r['label'] for r in t['rows']],'ABCDE')
            for r in t['rows']:
                self.assertAlmostEqual(r['wait_ms']+r['service_ms'],r['total_ms'])
        fixed = normalized(d)
        for t in fixed:
            self.assertAlmostEqual(t['seconds'],fixed[0]['seconds'])
        self.assertEqual(''.join(r['label'] for r in fixed[4]['rows']),'DEBCA')
