import random
import unittest
from continuous import POLICIES, Request, simulate
from scheduler_demo import workload, experiment


class SchedulerTests(unittest.TestCase):
    def test_rejection_and_idle(self):
        rows = [Request('X',0,8,9,1), Request('Y',15,8,8,1)]
        r = simulate(rows, 'Elastic', 2)
        self.assertEqual(r['rejected'], ['X'])
        self.assertEqual(r['ttft'], {'Y': 2})
        self.assertEqual(r['ticks'], 17)
        self.assertEqual(simulate(rows,'Priority',1)['frames'], [])

    def test_refill(self):
        jobs = [Request(n,0,1,k,k) for n,k in zip('ABC',[1,4,2])]
        a,b = [simulate(jobs,p,3,2)['frames'][1]['batch'] for p in POLICIES[:2]]
        self.assertEqual(a, ['B'])
        self.assertEqual(b, ['B','C'])

    def test_growth(self):
        jobs = [Request(n,0,7,4,4) for n in 'AB']
        r = simulate(jobs,'Elastic',2)
        self.assertEqual(r['frames'][1]['paused'], ['B'])
        self.assertEqual(r['replay'], 8)
        self.assertEqual(r['outputs'],simulate(jobs,'Reserved',2)['outputs'])

    def test_priority_width(self):
        jobs = [Request('A',0,1,5,5),Request('B',2,1,1,1,2)]
        r = simulate(jobs,'Priority',10,1)
        self.assertEqual(r['frames'][1]['paused'], ['A'])
        self.assertEqual(r['ttft']['B'], 2)
        self.assertEqual(r['replay'], 2)

    def test_no_partial_eviction(self):
        jobs = [Request('A',0,7,4,4,2), Request('B',0,1,5,5),
                Request('C',3,10,1,1,1)]
        r = simulate(jobs,'Priority',3)
        self.assertEqual(r['frames'][1]['paused'], [])
        self.assertEqual(r['frames'][1]['waiting'], ['C'])

    def test_recordings(self):
        self.assertEqual(len(experiment()['runs']),20)
        self.assertEqual(sum(r.output for r in workload()),160)

    def test_randomized(self):
        rng = random.Random(708)
        for _ in range(30):
            jobs = [Request(str(i),rng.randrange(20),rng.randint(1,15),12,
                            rng.randint(1,12),rng.randrange(3)) for i in range(6)]
            ref = simulate(jobs,'Static',4,1)['outputs']
            cap, width = rng.randint(4,10),rng.randint(1,4)
            for policy in POLICIES:
                result = simulate(jobs,policy,cap,width)
                self.assertEqual(result['outputs'], ref)
                for f in result['frames']:
                    self.assertLessEqual(f['budget'], cap)
                    self.assertLessEqual(sum(bool(n) for n in f['owners']), f['budget'])
                    self.assertLessEqual(len(f['batch']), width)
                    self.assertFalse(set(f['batch']) & set(f['waiting']))
                    self.assertTrue(all(jobs[int(n)].arrival <= f['start'] for n in f['batch']))
