#!/usr/bin/env python3
"""Exercise real aiohttp routes against mocked (no-model) manager monitor."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, AsyncMock
import sys
from aiohttp.test_utils import TestClient,TestServer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import volt as S
import volt_config as C

HOST={"Host":"127.0.0.1:8098"}
FEATURES={k:False for k in C.PROBE_FLAGS}

class RealHTTPNoModel(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="qa-http-",dir=Path(__file__).resolve().parent)
        self.monitor=patch.object(S.Manager,"monitor",new_callable=AsyncMock)
        self.monitor.start()
        self.app=S.make_app(Path(self.temp.name),8098,False)
        self.manager=self.app["manager"]
        # Never allow actual native launch from these route tests.
        self.start_guard=patch.object(self.manager,"start",side_effect=AssertionError("mock suite attempted heavy launch"))
        self.start_guard.start()
        self.server=TestServer(self.app,host="127.0.0.1")
        self.client=TestClient(self.server)
        await self.client.start_server()
    async def asyncTearDown(self):
        await self.client.close()
        self.start_guard.stop()
        self.monitor.stop()
        self.temp.cleanup()
    async def get(self,path,**headers):
        r=await self.client.get(path,headers={**HOST,**headers})
        body=await r.json()
        return r,body
    async def post(self,path,body,**headers):
        r=await self.client.post(path,json=body,headers={**HOST,**headers})
        return r,await r.json()
    async def test_capabilities_idle_and_security(self):
        r,b=await self.get("/api/capabilities")
        self.assertEqual(r.status,200)
        self.assertEqual(b["contextMax"],16384)
        self.assertEqual(r.headers.get("X-Content-Type-Options"),"nosniff")
        self.assertIn("frame-ancestors 'none'",r.headers.get("Content-Security-Policy",""))
        r,b=await self.get("/api/status")
        self.assertEqual(b["state"],"idle")
        self.assertIsNone(self.manager.proc)
        r,b=await self.get("/v1/models")
        self.assertEqual(b["data"][0]["id"],"gemma")
        for headers in ({"Host":"outside.invalid"},{"Origin":"https://outside.invalid"},{"Sec-Fetch-Site":"cross-site"}):
            r,b=await self.post("/api/settings",dict(C.DEFAULT),**headers)
            self.assertEqual(r.status,403)
    async def test_settings_validate_and_persist_without_start(self):
        r,b=await self.post("/api/settings",dict(C.DEFAULT,context=8192))
        self.assertEqual(r.status,200)
        self.assertEqual(b["settings"]["context"],8192)
        r,b=await self.get("/api/status")
        self.assertEqual(b["state"],"idle")
        for bad in (dict(C.DEFAULT,profile=["stable"]),dict(C.DEFAULT,context=True),
                    dict(C.DEFAULT,model="https://bad.invalid/model"),dict(C.DEFAULT,temperature=.5)):
            r,b=await self.post("/api/settings",bad)
            self.assertEqual(r.status,400)
            self.assertTrue(b.get("error"))
        r,b=await self.get("/api/settings")
        self.assertEqual(b["settings"]["context"],8192)
        self.assertEqual(S.Manager(Path(self.temp.name),self.manager.features).settings["context"],8192)
    async def test_bad_requests_never_launch(self):
        r=await self.client.post("/api/start",data="not JSON",headers={**HOST,"Content-Type":"text/plain"})
        self.assertEqual(r.status,400)
        for path,body in (
            ("/api/start",{"arbitrary":"argument"}),("/api/stop",{"pid":1}),
            ("/api/chat",{"message":[1]}),
            ("/v1/chat/completions",{"model":"https://bad.invalid/remote-model","messages":[]}),
            ("/v1/chat/completions",{"model":"gemma","messages":[],"stream":"yes"}),
            ("/v1/chat/completions",{"model":"gemma","messages":[],"backend_argv":["--bad"]}),
        ):
            r,b=await self.post(path,body)
            self.assertEqual(r.status,400,repr(b))
        self.assertIsNone(self.manager.proc)

if __name__=="__main__":
    unittest.main(verbosity=2)
