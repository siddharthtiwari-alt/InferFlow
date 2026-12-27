import json
import unittest
from random import Random
from spec_benchmark import ROOT, summarize
from speculative import lookup, replay, verify, sample_demo


class SpecTests(unittest.TestCase):
    def test_lookup(self):
        self.assertEqual(lookup([1,2,3,1,2,4,1,2],2,3),[4,1,2])
        self.assertEqual(lookup([3,4],3,4),[])

    def test_rejection(self):
        trace = replay([1,2,3,4,5,1,2],[3,9,5],2,3)
        self.assertEqual(trace[0]['hits'],1)
        self.assertEqual(trace[0]['emitted'],[3,9])

    def test_bonus_and_cap(self):
        for length in [1,2,3,4]:
            trace = replay([1,2,3,4,1,2],[3,4,5,6][:length],2,2)
            self.assertEqual(trace[0]['emitted'],[3,4,5][:length])

    def test_identity(self):
        rng = Random(7)
        for _ in range(100):
            tokens = [rng.randrange(4) for _ in range(80)]
            trace = replay([], tokens, 2, 8)
            self.assertEqual([x for f in trace for x in f['emitted']],tokens)

    def test_sampling(self):
        rng = Random(8)
        self.assertEqual(verify([0,1],[1,0],0,rng),(1,False))
        self.assertEqual(verify([.5,.5],[.5,.5],1,rng),(1,True))
        d = sample_demo()
        for count, prob in zip(d['counts'], d['p']):
            self.assertAlmostEqual(count/d['trials'],prob,delta=.015)

    def test_invalid(self):
        for p,q in [([1],[0,1]), ([1],[0]), ([1],[-1,2]), ([1,0],[0,1])]:
            with self.assertRaises(ValueError):
                verify(p,q,0,Random(0))

    def test_recording(self):
        rows = json.loads((ROOT/'data/spec_benchmark-results.json').read_text())
        self.assertEqual(len(rows),27)
        self.assertTrue(all(r['cache_tokens']==0 for r in rows))
        self.assertTrue(all(r['accepted']<=r['proposed'] for r in rows))
        self.assertTrue(any(r['accepted'] for r in rows))
        self.assertTrue(all(r['matches']==3 for r in summarize(rows)))
        rows[3]['ids'] = [-1]
        self.assertTrue(any(r['matches']<3 for r in summarize(rows)))
