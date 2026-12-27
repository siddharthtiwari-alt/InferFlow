import json
import unittest
import httpx
from routing import ROOT, Router, PROMPTS, run, percentile
from monitor import app, render


class Tests(unittest.TestCase):
    def test_feedback(self):
        route = Router()
        self.assertEqual(route.choose('Repeat','Adaptive')[0],4)
        route.feedback('Repeat',0,4)
        self.assertEqual(route.choose('Repeat','Adaptive')[0],0)
        self.assertEqual(route.choose('Repeat','Adaptive'),(4,'probe'))
        route.feedback('Repeat',4,4)
        self.assertEqual(route.choose('Repeat','Adaptive')[0],4)

    def test_no_proposals(self):
        route = Router()
        route.feedback('Repeat',0,0)
        self.assertLess(route.scores['Repeat'],.5)
        self.assertEqual(route.choose('Repeat','Draft 4')[0],4)
        self.assertEqual(route.choose('Repeat','Ordinary')[0],0)

    def test_percentiles(self):
        self.assertIsNone(percentile([], .5))
        self.assertEqual(percentile([5,3,1,2],.5),2)
        self.assertEqual(percentile(list(range(12)),.95),11)

    def test_failure(self):
        class Down:
            def stream(self,data):
                raise TimeoutError()
        s = run({0:Down()},'Ordinary',1,prompts=PROMPTS[:1])['stats']
        self.assertEqual((s['done'],s['failed'],s['tps']),(0,1,0))

    def test_recording(self):
        base = json.loads((ROOT/'data/routing-results.json').read_text())
        controls = json.loads((ROOT/'data/controls.json').read_text())
        ref = next(r for r in base if r['policy']=='Adaptive' and r['clients']==4)
        for r in controls:
            self.assertEqual([a['backend'] for a in r['rows']],[a['draft'] for a in ref['rows']])
        for r in base+controls:
            self.assertEqual(len(r['rows']),12)
            self.assertEqual(r['stats']['done']+r['stats']['failed'],12)
        self.assertNotIn('__DATA__',render())


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_api(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://testserver') as c:
            self.assertEqual((await c.get('/status')).status_code,200)
            self.assertEqual((await c.post('/run?clients=2&policy=Adaptive')).status_code,400)
            self.assertEqual((await c.post('/run?clients=100&policy=Adaptive',
                headers={'x-inferflow':'run'})).status_code,400)
