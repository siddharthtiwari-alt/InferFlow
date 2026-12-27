"""Regression tests for the dashboard, controls and public file boundary."""
import unittest
from unittest.mock import patch

import httpx

import build_studio
from routing import percentile
from studio import app


class EvidenceTests(unittest.TestCase):
    def test_summary(self):
        data = build_studio.evidence()
        self.assertEqual(len(data['panels']), 9)
        self.assertEqual(data['requests'], 96)
        self.assertEqual(data['comparisons'], 72)
        self.assertEqual(data['panels'][6]['kind'], 'Simulation')
        self.assertEqual(data['panels'][5]['kind'], 'Projection')

    def test_control_alignment(self):
        original = build_studio.read
        def stale(name):
            value = original(name)
            if name=='data/controls.json':
                value[0]['rows'][0]['backend'] = -1
            return value
        with patch.object(build_studio,'read',side_effect=stale), self.assertRaises(ValueError):
            build_studio.evidence()

    def test_detect_changed_id(self):
        original = build_studio.read
        def changed(name):
            value = original(name)
            if name=='data/controls.json':
                value[0]['rows'][0]['ids'] = [-1]
            return value
        expected = build_studio.evidence()['matches']
        with patch.object(build_studio,'read',side_effect=changed):
            self.assertEqual(build_studio.evidence()['matches'],expected-1)

    def test_invalid_percentile(self):
        for p in (0,-1,1.01):
            with self.assertRaises(ValueError):
                percentile([1,2],p)


class StudioTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://testserver')

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_reports(self):
        response = await self.client.get('/')
        self.assertIn('data-live="on"', response.text)
        self.assertNotIn('__DATA__', response.text)
        for name in build_studio.FILES:
            r = await self.client.get('/'+name)
            self.assertEqual(r.status_code,200)
            self.assertIn('text/html',r.headers['content-type'])

    async def test_private_files(self):
        for path in ('/.env','/server.log','/engine.py','/runtime/model.gguf','/.git/config'):
            self.assertEqual((await self.client.get(path)).status_code,404)

    async def test_monitor(self):
        self.assertEqual((await self.client.get('/monitor/')).status_code,200)
        self.assertEqual((await self.client.get('/monitor/status')).status_code,200)
        self.assertEqual((await self.client.post('/monitor/run?policy=Adaptive&clients=1')).status_code,400)
