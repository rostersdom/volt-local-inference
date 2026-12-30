#!/usr/bin/env python3
"""Independent Volt regression suite: real configuration/Manager, mocked native I/O.

Run with an installed aiohttp Python. All state is synthetic private temp;
no GGUF is loaded, hashed, or executed. No browser/model is launched.
"""
from pathlib import Path
import asyncio
import hashlib
import json
import math
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import volt_config as C
import volt as V

FEATURES={k:False for k in C.PROBE_FLAGS}
ROOT=Path(__file__).resolve().parents[1]
def fixture_runtime(base,modules=("stable",)):
    p=Path(base)
    return C.RuntimeSpec(p/"backend",p/"cuda",p/"target.gguf",p/"assistant.gguf",
                         {k:p/(k+".so") for k in modules})

class ConfigContract(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="volt-mock-contract-")
        self.base=Path(self.temp.name)
        self.r=fixture_runtime(self.base)
        self.patch=patch.object(C,"RUNTIME",self.r);self.patch.start()
        self.defaults=dict(C.DEFAULT,profile="stable")
    def tearDown(self):
        self.patch.stop();self.temp.cleanup()
    def test_default_2048_and_configurable_cap(self):
        self.assertEqual(self.defaults["max_tokens"],2048)
        self.assertEqual(C.validate(dict(self.defaults,max_tokens=3840),FEATURES)["max_tokens"],3840)
        self.assertEqual(C.validate(dict(self.defaults,context=16384,max_tokens=4096),FEATURES)["max_tokens"],4096)
        for changes in ({"max_tokens":3841},{"max_tokens":4096},{"max_tokens":True},
                        {"context":16384,"max_tokens":4097},{"context":20480},
                        {"context":4097},{"context":8192,"timeout":299}):
            with self.subTest(changes=changes):
                with self.assertRaises(C.InvalidSettings):C.validate(dict(self.defaults,**changes),FEATURES)
    def test_available_profiles_match_local_optional_modules(self):
        ids={x["id"] for x in C.profile_info(FEATURES)}
        self.assertEqual(ids,{"stable","quality","gpu"})
        for p in ("previous","original"):
            with self.assertRaises(C.InvalidSettings):C.validate(dict(self.defaults,profile=p),FEATURES)
        with patch.object(C,"RUNTIME",fixture_runtime(self.base,())):
            caps=C.capabilities(FEATURES)
            self.assertEqual({x["id"] for x in caps["profiles"]},{"quality","gpu"})
            self.assertEqual(caps["contextMax"],4096)
        with patch.object(C,"RUNTIME",None):
            with self.assertRaises(C.ConfigError):C.build_backend(self.defaults,FEATURES,12345)
    def test_true_effective_backend_and_key_not_public(self):
        token="mock-session-key"
        with patch.object(C,"verify_runtime",return_value={"verified":True}):
            args,env,info=C.build_backend(dict(self.defaults,context=16384),FEATURES,12345,token)
            def arg(k):return args[args.index(k)+1]
            self.assertEqual(arg("--host"),"127.0.0.1")
            self.assertEqual(arg("--port"),"12345")
            self.assertEqual(arg("--ctx-size"),"16384")
            self.assertEqual(arg("--fit-ctx"),"16384")
            self.assertEqual(arg("--ubatch-size"),"32")
            self.assertEqual(arg("--cache-type-k"),"f16")
            self.assertEqual(arg("--cache-type-v"),"f16")
            self.assertIn("--no-context-shift",args)
            self.assertEqual(arg("--api-key"),token)
            self.assertNotIn(token,json.dumps(info))
            self.assertEqual(env["LD_PRELOAD"],str(self.r.native_modules["stable"]))
        with patch.object(C,"verify_runtime",return_value={"verified":True}):
            args,env,info=C.build_backend(dict(self.defaults,profile="quality"),FEATURES,12346)
            self.assertEqual(env["LD_PRELOAD"],"","Full target must not use approximate native preload")
            self.assertFalse(info["approximate"])
    def test_env_whitelist_no_inherited_secrets_or_proxy(self):
        with patch.dict(os.environ,{"PATH":"/bin","HOME":str(self.base),
                "OPENAI_API_KEY":"mock-secret","ANTHROPIC_API_KEY":"mock-secret",
                "HTTP_PROXY":"https://outside.invalid","LD_PRELOAD":"/bad.so",
                "LLAMA_ARG_CTX_SIZE":"999999","GGML_X":"bad"},clear=True):
            clean=C.env_for({"LD_PRELOAD":"/safe-local.so"})
        for k in ("OPENAI_API_KEY","ANTHROPIC_API_KEY","HTTP_PROXY","LLAMA_ARG_CTX_SIZE","GGML_X"):
            self.assertNotIn(k,clean)
        self.assertEqual(clean["LD_PRELOAD"],"/safe-local.so")
        self.assertEqual(clean["NO_PROXY"],"127.0.0.1,localhost")
    def test_hash_verification_cache_mutation_rejected(self):
        p=self.base/"placeholder"
        p.write_bytes(b"abcd")
        expected=hashlib.sha256(b"abcd").hexdigest()
        with patch.dict(C._CHECKED,{},clear=True):
            C.check_hash(p,expected,"fixture")
            C.check_hash(p,expected,"fixture")
            p.write_bytes(b"efgh")
            with self.assertRaises(C.ConfigError):C.check_hash(p,expected,"fixture")
    def test_secure_data_dirs_default_and_symlink(self):
        with patch.dict(os.environ,{"HOME":str(self.base/"h"),"XDG_DATA_HOME":str(self.base/"private"),
                                    "XDG_CONFIG_HOME":str(self.base/"config")},clear=True):
            self.assertEqual(C.default_data_dir(),self.base/"private"/"volt")
            self.assertEqual(C.default_config_path(),self.base/"config"/"volt"/"runtime.json")
        okay=self.base/"data";okay.mkdir(mode=0o700)
        self.assertEqual(V.secure_data_dir(okay),okay.resolve())
        bad=self.base/"public";bad.mkdir(mode=0o755)
        with self.assertRaises(C.ConfigError):V.secure_data_dir(bad)
        link=self.base/"link";link.symlink_to(okay,target_is_directory=True)
        with self.assertRaises(C.ConfigError):V.secure_data_dir(link)
    def test_global_backend_lock_conflict_and_unsafe_file(self):
        # Redirect only the lock's directory; never acquire the real runtime lock.
        lockfile=self.base/f"volt-native-{os.getuid()}.lock"
        with patch.object(V,"Path",side_effect=lambda x:self.base if str(x)=="/tmp" else Path(x)):
            fd=V.acquire_backend_lock()
            try:
                with self.assertRaises(V.Conflict):V.acquire_backend_lock()
            finally:os.close(fd)
            fd=V.acquire_backend_lock();os.close(fd)
            lockfile.chmod(0o666)
            with self.assertRaises(V.Conflict):V.acquire_backend_lock()
            lockfile.unlink()
            target=self.base/"placeholder";target.write_text("unchanged")
            lockfile.symlink_to(target)
            with self.assertRaises(V.Conflict):V.acquire_backend_lock()
            self.assertEqual(target.read_text(),"unchanged")

    def test_telemetry_rejects_nonfinite_or_impossible_sensor_values(self):
        for row in ("0, RTX 2050, NaN, 100, 4096, 3996",
                    "0, RTX 2050, inf, 100, 4096, 3996",
                    "0, RTX 2050, 65, 5000, 4096, 0",
                    "0, RTX 2050, 65, 0, 0, 0"):
            with self.subTest(row=row):
                with patch.object(V.subprocess,"run",return_value=SimpleNamespace(stdout=row)):
                    with self.assertRaises((OSError,ValueError)):
                        V.gpu_stats()
        class Label:
            name="temp1_label"
            def read_text(self):return "Package id 0"
            def with_name(self,name):return SimpleNamespace(read_text=lambda:"-273000")
        directory=SimpleNamespace(glob=lambda pattern:[Label()])
        with patch.object(V,"Path",return_value=directory):
            with self.assertRaises((OSError,ValueError)):V.cpu_c()

    def test_source_descendant_cannot_be_private_data(self):
        with tempfile.TemporaryDirectory(prefix="volt-private-reject-",dir=ROOT/"tests") as folder:
            with self.assertRaises(C.ConfigError):V.secure_data_dir(Path(folder))

    def test_continuation_payload_preserves_exact_text(self):
        partial="\n```python\nprint('привет')\n  "
        messages=[{"role":"user","content":"Write code."},{"role":"assistant","content":partial}]
        result=C.build_request(messages,self.defaults,continuation=True)
        self.assertEqual(result["messages"][-1],messages[-1])
        self.assertEqual(result["continue_final_message"],"content")
        self.assertFalse(result["add_generation_prompt"])
        self.assertFalse(result["cache_prompt"])
        with self.assertRaises(C.InvalidSettings):
            C.build_request([{"role":"assistant","content":""}],self.defaults,continuation=True)


class MockTemplateResponse:
    def __init__(self,result):self.result=result;self.status=200
    async def __aenter__(self):return self
    async def __aexit__(self,*args):pass
    async def json(self):return self.result

class MockTemplateSession:
    def __init__(self,n,correct=True):self.n=n;self.correct=correct;self.calls=[];self.closed=False
    async def __aenter__(self):return self
    async def __aexit__(self,*args):self.closed=True
    def post(self,url,json,headers):
        self.calls.append((url,json,headers))
        if url.endswith("/apply-template"):
            return MockTemplateResponse({"prompt":"MOCK:"+ (json["messages"][-1]["content"] if self.correct
                                                         else json["messages"][-1]["content"].strip()+"!" )})
        return MockTemplateResponse({"tokens":list(range(self.n))})
    async def close(self):self.closed=True

class MockStream:
    def __init__(self,events):
        self.events=iter(events)
        self.closed=False
        self.status=200
        self.content=self
    async def __aenter__(self):return self
    async def __aexit__(self,*args):self.closed=True
    async def readline(self):
        event=next(self.events,None)
        if event is None:return b""
        if event=="DONE":return b"data: [DONE]\n"
        return ("data: "+json.dumps(event,ensure_ascii=False)+"\n").encode()
    def close(self):self.closed=True

class MockNativeSession:
    def __init__(self,response):self.response=response;self.closed=False;self.calls=[]
    async def __aenter__(self):return self
    async def __aexit__(self,*args):self.closed=True
    def post(self,url,json,headers):
        self.calls.append((url,json,headers));return self.response
    async def close(self):self.closed=True

class ManagerContract(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="volt-mock-manager-")
        self.base=Path(self.temp.name)
        self.runtime=patch.object(C,"RUNTIME",fixture_runtime(self.base));self.runtime.start()
        self.m=V.Manager(self.base/"private-data",FEATURES)
        self.m.proc=SimpleNamespace(pid=999999,returncode=None)
        self.m.effective=dict(self.m.settings)
        self.m.state="ready";self.m.url="http://127.0.0.1:23456";self.m.token="mock-session-key"
    async def asyncTearDown(self):
        self.runtime.stop();self.temp.cleanup()

    async def begin(self,n,*args,correct=True,**kw):
        session=MockTemplateSession(n,correct)
        with patch.object(V,"ClientSession",return_value=session):
            g=await self.m.begin(*args,**kw)
        return g,session
    async def sample_partial(self):
        g,_=await self.begin(50,[{"role":"user","content":"Test"}],store=True)
        g.assistant="UTF8 α  \n```";g.finish="length"
        await self.m.finish(g)
        return g
    async def test_ui_context_clamp_not_silent_api_or_saved_setting(self):
        g,_=await self.begin(3700,[{"role":"user","content":"Test"}],store=True)
        self.assertEqual(g.payload["max_tokens"],364)
        self.assertEqual(g.output_requested,2048)
        self.assertTrue(g.output_limited_by_context)
        self.assertEqual(self.m.settings["max_tokens"],2048)
        g.assistant="PART";g.finish="length"
        await self.m.finish(g)
        self.assertEqual(self.m.history[-1]["limit_kind"],"context")
        with self.assertRaises(C.InvalidSettings):
            await self.begin(3700,[{"role":"user","content":"Test"}],store=False)
        self.assertEqual(self.m.state,"ready")
        with self.assertRaises(C.InvalidSettings):
            await self.begin(4060,[{"role":"user","content":"Test"}],store=True)
        self.assertEqual(self.m.state,"ready")
    async def test_exact_continuation_and_latest_only(self):
        g=await self.sample_partial()
        prefix=self.m.history[-1]["content"]
        old=[dict(x) for x in self.m.history]
        with self.assertRaises(V.LaunchError):
            await self.begin(110,None,store=True,continuation_turn_id=g.ident,correct=False)
        self.assertEqual(self.m.history,old)
        self.assertEqual(self.m.state,"ready")
        nxt,session=await self.begin(110,None,store=True,continuation_turn_id=g.ident)
        self.assertEqual(session.calls[0][1]["messages"][-1]["content"],prefix)
        self.assertEqual(session.calls[0][1]["continue_final_message"],"content")
        self.assertEqual(nxt.payload["messages"][-1]["content"],prefix)
        nxt.assistant="suffix";nxt.finish="stop"
        await self.m.finish(nxt)
        self.assertEqual(len(self.m.history),2)
        self.assertEqual(self.m.history[-1]["content"],prefix+"suffix")
        self.assertEqual(self.m.history[-1]["continued_count"],1)
        with self.assertRaises(V.Conflict):
            await self.begin(110,None,store=True,continuation_turn_id=g.ident)
    async def test_runtime_changes_pending_dynamic_generation_changes_no_restart(self):
        await self.m.change(dict(self.m.settings,max_tokens=64))
        self.assertFalse(self.m.pending())
        await self.m.change(dict(self.m.settings,context=8192))
        self.assertTrue(self.m.pending())
        self.assertEqual(self.m.settings_response()["effective"]["context"],4096)
        self.assertEqual(self.m.settings_response()["settings"]["context"],8192)

    @staticmethod
    def events(timing=None,reason=False):
        t={"prompt_n":64,"predicted_n":10,"prompt_ms":1000,
           "predicted_ms":200,"cache_n":0}
        if timing is not None:t.update(timing)
        return [
            {"choices":[{"delta":{"reasoning_content":"injected" } if reason else {"content":"72"}}]},
            {"choices":[{"delta":{},"finish_reason":"stop"}],
             "timings":t,"usage":{"prompt_tokens":64,"completion_tokens":10,"total_tokens":74}},
            "DONE",
        ]

    async def stream(self,g,events):
        mock=MockNativeSession(MockStream(events))
        observed={}
        def fake_session(*args,**kw):
            observed.update(kw);return mock
        with patch.object(V,"ClientSession",side_effect=fake_session):
            async for _ in self.m.stream_backend(g):pass
        return observed
    async def test_measured_metrics_and_no_total_stream_timeout(self):
        g,_=await self.begin(64,[{"role":"user","content":"Test"}],store=False)
        self.assertIsNone(self.m.metrics)
        settings=await self.stream(g,self.events())
        self.assertIsNone(settings["timeout"].total)
        self.assertEqual(settings["timeout"].sock_read,self.m.settings["timeout"])
        self.assertEqual(g.metrics["prompt_per_second"],64.0)
        self.assertEqual(g.metrics["predicted_per_second"],45.0)
        self.assertEqual(g.metrics["used_context"],74)
        self.assertEqual(g.metrics["requested_output_limit"],2048)
        await self.m.finish(g)
        self.assertEqual(self.m.status()["metrics"]["predicted_per_second"],45.0)
    async def test_cache_hit_and_missing_timing_and_reasoning_are_not_fake_success(self):
        for events in (self.events({"cache_n":1}),[{"choices":[{"delta":{"content":"x"},"finish_reason":"stop"}]},"DONE"],self.events(reason=True)):
            with self.subTest(events=events):
                g,_=await self.begin(64,[{"role":"user","content":"Test"}],store=False)
                with self.assertRaises(V.LaunchError):await self.stream(g,events)
                self.assertIsNone(g.metrics)
                await self.m.finish(g,error=True)
    async def test_impossible_native_metrics_never_exposed(self):
        for bad in ({"prompt_n":-1},{"predicted_n":-5},{"prompt_ms":-1},
                    {"prompt_ms":float("nan")},{"predicted_ms":float("inf")},
                    {"prompt_n":4096,"predicted_n":20},{"predicted_n":4096}):
            with self.subTest(bad=bad):
                g,_=await self.begin(64,[{"role":"user","content":"Test"}],store=False)
                with self.assertRaises((V.LaunchError,ValueError,TypeError)):
                    await self.stream(g,self.events(bad))
                self.assertIsNone(g.metrics)
                await self.m.finish(g,error=True)
    async def test_status_does_not_expose_internal_backend_key(self):
        status=self.m.status()
        self.assertNotIn(self.m.token,json.dumps(status))
        self.assertNotIn(self.m.url,json.dumps(status))
        self.assertIsNone(status["metrics"])

if __name__=="__main__":
    unittest.main(verbosity=2)
