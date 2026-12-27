import json
import unittest
from engine import consume, payload, ROOT
from baseline import ROUNDS, SIZES, LIMIT


class InferenceTests(unittest.TestCase):
    def test_config(self):
        d = payload('Hello',32)
        self.assertTrue(d['stream'])
        self.assertFalse(d['cache_prompt'])
        self.assertEqual(d['n_predict'],32)
        self.assertIn('Hello',d['prompt'])

    def test_validation(self):
        for q,n in [(' ',1),('x',0),('x',257),('<|im_end|>',2)]:
            with self.assertRaises(ValueError):
                payload(q,n)

    def test_stream(self):
        events = [dict(content=' '),dict(content='Hello'),dict(content='!',tokens=[1]),
                  dict(stop=True,stop_type='limit',tokens_evaluated=7,tokens_predicted=3,
                       timings=dict(prompt_ms=9,cache_n=0,predicted_ms=20))]
        seen = []
        r = consume(events,seen.append,iter([0,.01,.02,.03,.04]).__next__)
        self.assertEqual(''.join(seen),r['text'])
        self.assertEqual((r['ttft_ms'],r['visible_ms'],r['total_ms']),(10,20,40))
        self.assertEqual(r['stop'],'limit')

    def test_interruption(self):
        with self.assertRaises(RuntimeError):
            consume([dict(content='partial')])

    def test_empty(self):
        with self.assertRaises(RuntimeError):
            consume([dict(stop=True)])

    def test_truncation(self):
        with self.assertRaises(ValueError):
            consume([dict(stop=True,truncated=True)])

    def test_recording(self):
        data = json.loads((ROOT/'data/baseline.json').read_text(encoding='utf8'))
        self.assertEqual(len(data['rows']),ROUNDS*len(SIZES))
        for n in range(1,ROUNDS+1):
            self.assertCountEqual([r['size'] for r in data['rows'] if r['round']==n],SIZES)
        for r in data['rows']:
            self.assertTrue(0<r['ttft_ms']<=r['visible_ms']<=r['total_ms'])
            self.assertEqual(r['cache_tokens'],0)
            self.assertTrue(0<r['output_tokens']<=LIMIT)
            self.assertTrue(r['text'].strip())
