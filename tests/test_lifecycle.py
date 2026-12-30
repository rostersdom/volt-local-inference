#!/usr/bin/env python3
"""Mocked safety regression tests for the actual Studio Manager. No backend."""
from pathlib import Path
import asyncio
import inspect
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import volt as S
import volt_config as C

FEATURES={k:False for k in C.PROBE_FLAGS}

def fake_manager(folder):
    m=S.Manager(Path(folder),FEATURES)
    m.proc=SimpleNamespace(pid=999999,returncode=None)
    m.url="http://127.0.0.1:54321"
    m.token="dummy-test-token"
    m.effective=dict(C.DEFAULT)
    m.state="generating"
    return m

def generation(m,stored=True):
    # Future-safe fixture: support optional captured ownership fields.
    params=inspect.signature(S.Generation).parameters
    kw={}
    if "url" in params:kw["url"]=m.url
    if "headers" in params:kw["headers"]=m.headers()
    if "history_epoch" in params:kw["history_epoch"]=getattr(m,"history_epoch",0)
    if "user_index" in params:kw["user_index"]=0
    g=S.Generation("mock",m.proc,{"messages":[]},dict(C.DEFAULT),**kw)
    g.stored_user=stored
    g.assistant="72" if stored else ""
    if stored:
        m.history=[{"role":"user","content":"Test","time":"now","turn_id":g.ident}]
    m.gen=g
    return g


class LifecycleQA(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="qa-mock-",dir=Path(__file__).resolve().parent)
        self.m=fake_manager(self.temp.name)
    async def asyncTearDown(self):
        self.temp.cleanup()

    async def test_finalize_is_idempotent(self):
        g=generation(self.m)
        await self.m.finish(g)
        await self.m.finish(g,error=True)
        answers=[x for x in self.m.history if x["role"]=="assistant"]
        self.assertEqual(len(answers),1,"A late failed stream must not append duplicate assistant history.")
        self.assertTrue(g.done.is_set())

    async def test_cancelled_turn_excluded_from_next_prompt(self):
        g=generation(self.m)
        g.cancelled=True
        await self.m.finish(g,error=True)
        self.assertEqual(len(self.m.history),2)
        self.assertTrue(all(x.get("cancelled") for x in self.m.history))
        self.assertEqual([x for x in self.m.history if not x.get("cancelled")],[])

    async def test_stale_generation_cannot_write_after_new_chat(self):
        g=generation(self.m)
        # Represents an old response unwinding after the owned process stopped.
        self.m.gen=None
        self.m.proc=None
        self.m.state="idle"
        await self.m.new_chat()
        await self.m.finish(g,error=True)
        self.assertEqual(self.m.history,[],"Old late assistant contaminated the new conversation.")

    async def test_cancel_timeout_cannot_release_ready_just_from_idle_slot(self):
        g=generation(self.m,stored=False)
        self.m.slot_idle=AsyncMock(return_value=True)
        self.m.stop=AsyncMock(return_value={"ok":True,"state":"idle"})
        async def pretend_done_timeout(awaitable,timeout):
            if inspect.iscoroutine(awaitable):awaitable.close()
            raise asyncio.TimeoutError
        with patch.object(S.asyncio,"wait_for",pretend_done_timeout):
            await self.m.cancel()
        self.assertTrue(self.m.stop.await_count or self.m.state!="ready",
                        "Cancel released ready even though prior request never completed.")

    async def test_never_post_cancelled_or_stale_request(self):
        for reason in ("cancelled","stale_proc"):
            with self.subTest(reason=reason):
                g=generation(self.m,stored=False)
                if reason=="cancelled":
                    g.cancelled=True
                else:
                    self.m.proc=SimpleNamespace(pid=999998,returncode=None)
                # A session object itself does not connect; guard must prohibit actual POST.
                session=MagicMock()
                session.__aenter__=AsyncMock(return_value=session)
                session.__aexit__=AsyncMock(return_value=False)
                session.post=MagicMock(side_effect=AssertionError("attempted upstream POST"))
                with patch.object(S,"ClientSession",return_value=session):
                    try:
                        async for _ in self.m.stream_backend(g):pass
                    except (S.Conflict,S.LaunchError,asyncio.CancelledError):
                        pass
                self.assertEqual(session.post.call_count,0,"Cancelled/stale generation tried to contact backend.")

    async def test_isolated_history_dirs(self):
        a,b=Path(self.temp.name)/"a",Path(self.temp.name)/"b"
        one=S.Manager(a,FEATURES);two=S.Manager(b,FEATURES)
        await one.change(dict(C.DEFAULT,max_tokens=64))
        one.history=[{"role":"user","content":"only in A"}];await one.save_history()
        self.assertEqual(two.history,[])
        self.assertEqual(two.settings["max_tokens"],C.DEFAULT["max_tokens"])
        relaunched=S.Manager(a,FEATURES)
        self.assertEqual(relaunched.history,one.history)
        self.assertEqual(relaunched.settings["max_tokens"],64)
        await relaunched.new_chat()
        self.assertEqual(relaunched.history,[])
        self.assertEqual(len(list((a/"chats").glob("*.json"))),1)


if __name__=="__main__":
    unittest.main(verbosity=2)
