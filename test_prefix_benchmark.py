import json
import unittest
import httpx
from attention import attend, demo, kv_bytes
from prefix_benchmark import common, ROOT, CASES, run
from prefix_lab import app, render


class CacheTests(unittest.TestCase):
    def test_first_mismatch(self):
        self.assertEqual(common([4, 5, 6], [4, 8, 6]), 1)
        self.assertEqual(common([], [1]), 0)
        self.assertEqual(common([1, 3], [1]), 1)

    def test_incremental(self):
        trace = demo()
        self.assertEqual(trace[0]['output'], [1, 1])
        for i, row in enumerate(trace, 1):
            self.assertEqual(len(row['weights']), i)
            self.assertAlmostEqual(sum(row['weights']), 1)

    def test_softmax(self):
        self.assertEqual(attend([1000], [[1], [1]], [[1], [5]]), ([.5, .5], [3]))

    def test_memory(self):
        self.assertEqual(kv_bytes(2048), 224*2**20)

    def test_reject_inconsistent_counts(self):
        class Fake:
            def stream(self, data):
                yield dict(content='OK', stop=True, tokens_evaluated=3, tokens_predicted=1,
                           stop_type='limit', timings=dict(cache_n=1, prompt_n=1,
                                                           prompt_ms=1, predicted_ms=0))
        with self.assertRaises(RuntimeError):
            run(Fake(), 'hello', True, 3)
        with self.assertRaises(RuntimeError):
            run(Fake(), 'hello', False, 2)

    def test_recordings(self):
        rows = json.loads((ROOT/'data/prefix_benchmark-results.json').read_text())
        for name in CASES:
            group = [r for r in rows if r['case']==name]
            self.assertEqual(sorted(r['first'] for r in group), ['off']*2+['on']*2)
            for r in group:
                self.assertEqual(r['off']['cache_tokens'], 0)
                self.assertLessEqual(r['on']['cache_tokens'], r['match'])
                self.assertEqual(r['on']['cache_tokens']+r['on']['fresh'], r['length'])



class LabTests(unittest.IsolatedAsyncioTestCase):
    async def test_lab(self):
        self.assertNotIn('__DATA__', render())
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            self.assertEqual((await client.get('/')).status_code, 200)
            self.assertEqual((await client.post('/compare?case=unknown')).status_code, 400)
