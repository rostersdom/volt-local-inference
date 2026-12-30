#!/usr/bin/env python3
"""Portable HTTP integration on a temporary loopback fixture; no real backend."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, AsyncMock
from aiohttp.test_utils import TestClient, TestServer
from test_volt_contract import C, V, fixture_runtime

PORT=39897
HOST=f'127.0.0.1:{PORT}'
class HttpRelease(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='volt-http-release-')
        self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name)
        self.runtime=patch.object(C,'RUNTIME',fixture_runtime(self.base));self.runtime.start();self.addCleanup(self.runtime.stop)
        self.mon=patch.object(V.Manager,'monitor',new=AsyncMock());self.mon.start();self.addCleanup(self.mon.stop)
        self.start=patch.object(V.Manager,'start',new=AsyncMock(side_effect=AssertionError('No model may launch in this suite')));self.start.start();self.addCleanup(self.start.stop)
        self.app=V.make_app(self.base/'data',PORT,False)
        self.manager=self.app['manager']
        self.client=TestClient(TestServer(self.app));await self.client.start_server()
    async def asyncTearDown(self):
        await self.client.close()
    async def send(self,method,path,expected=200,headers=None,**kwargs):
        h=dict(Host=HOST);h.update(headers or {})
        resp=await self.client.request(method,path,headers=h,**kwargs)
        raw=await resp.text()
        self.assertEqual(resp.status,expected,f'{method} {path}: {raw[:100]}')
        return json.loads(raw),resp.headers
    async def test_capabilities_no_secret_idle_telemetry_null(self):
        caps,h=await self.send('GET','/api/capabilities')
        self.assertTrue(caps['local_only']);self.assertEqual({x['id'] for x in caps['profiles']},{'stable','quality','gpu'})
        self.assertEqual(caps['contextMax'],16384);self.assertIn('pinned external',caps['runtime'])
        status,_=await self.send('GET','/api/status');self.assertEqual(status['state'],'idle');self.assertIsNone(status['metrics']);self.assertIsNone(status['backend']);self.assertTrue(all(v is None for v in status['telemetry'].values()))
        self.assertIn('no-store',h['Cache-Control']);self.assertIn("connect-src 'self'",h['Content-Security-Policy'])
        self.manager.token='mock-secret';status,_=await self.send('GET','/api/status');self.assertNotIn('mock-secret',json.dumps(status))
    async def test_reject_host_origin_and_cross_site(self):
        for h in ({'Host':'outside.invalid'},{'Origin':'https://outside.invalid'},{'Origin':'null'},{'Sec-Fetch-Site':'cross-site'}):
            with self.subTest(headers=h):await self.send('GET','/api/status',403,headers=h)
        await self.send('GET','/api/status',headers={'Host':f'localhost:{PORT}','Origin':f'http://localhost:{PORT}'})
        await self.send('POST','/api/start',403,headers={'Origin':'https://outside.invalid'},json={})
        self.manager.start.assert_not_awaited()
    async def test_settings_validate_and_persist_without_start(self):
        current,_=await self.send('GET','/api/settings');self.assertEqual(current['settings']['max_tokens'],2048)
        for bad in ({'profile':'previous'},{'model':'https://outside.invalid'},{'max_tokens':4096},{'temperature':0.5},{'thinking':True},{'unknown':1}):
            with self.subTest(bad=bad):await self.send('POST','/api/settings',400,json=dict(current['settings'],**bad))
        valid=dict(current['settings'],context=8192,max_tokens=4096,timeout=900)
        saved,_=await self.send('POST','/api/settings',json=valid);self.assertEqual(saved['settings'],valid)
        self.assertFalse(saved['running']);self.assertFalse(saved['restart_required']);self.manager.start.assert_not_awaited()
        self.assertEqual(V.Manager(self.manager.data,self.manager.features).settings,valid)
        await self.send('POST','/api/settings',400,data='{bad',headers={'Content-Type':'application/json'})
        await self.send('POST','/api/settings',400,data='not-json')
    async def test_openai_models_request_validation(self):
        d,_=await self.send('GET','/v1/models');self.assertEqual([x['id'] for x in d['data']],['gemma'])
        base={'model':'gemma','messages':[{'role':'user','content':'fixture'}]}
        for bad in ({'model':'https://outside.invalid'},{'stream':'yes'},{'url':'https://outside.invalid'}):await self.send('POST','/v1/chat/completions',400,json=dict(base,**bad))
        await self.send('POST','/v1/chat/completions',409,json=base)
        await self.send('POST','/api/chat',400,json={'message':''})
        await self.send('POST','/api/chat',409,json={'message':'fixture'})
    async def test_history_continuation_and_isolation(self):
        await self.send('POST','/api/continue',400,json={'turn_id':'not an id'})
        await self.send('POST','/api/continue',409,json={'turn_id':'ab12cd34ef56ab78'})
        rows=[{'role':'user','content':'fixture only'},{'role':'assistant','content':'synthetic partial'}]
        self.manager.history=rows;await self.manager.save_history()
        d,_=await self.send('GET','/api/history');self.assertEqual(d['messages'],rows)
        isolated=V.Manager(self.base/'other-data',self.manager.features);self.assertEqual(isolated.history,[])
        await self.send('POST','/api/new-chat',400,json={'unexpected':True})
        d,_=await self.send('POST','/api/new-chat',json={});self.assertEqual(d['messages'],[])
        files=list((self.manager.data/'chats').glob('*.json'));self.assertEqual(len(files),1);self.assertEqual(json.loads(files[0].read_text()),rows)
        self.assertEqual(V.Manager(self.manager.data,self.manager.features).history,[])
        await self.send('GET','/history.json',404)
        await self.send('GET','/runtime.json',404)
        self.assertEqual(isolated.history,[])

if __name__=='__main__':unittest.main(verbosity=2)
