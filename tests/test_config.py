#!/usr/bin/env python3
"""Independent pure tests of studio_config; mocks backend launch, no native work."""
from pathlib import Path
import math
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import volt_config as C

NONE = {k: False for k in C.PROBE_FLAGS}
YES = dict(C.PROBE_FLAGS)


class ValidationTests(unittest.TestCase):
    def assertInvalid(self, *args, **changes):
        base=dict(C.DEFAULT, **changes)
        with self.assertRaises(C.InvalidSettings):
            C.validate(base,NONE if not args else args[0])

    def test_allowed_contexts_and_thresholds(self):
        for size in (4096,6144,8192,16384):
            s=C.validate(dict(C.DEFAULT,context=size),NONE)
            self.assertEqual(s["context"],size)
        for size in (4097,4095,0,16640,24576):
            self.assertInvalid(context=size)
        self.assertInvalid(context=8192,timeout=299)
        self.assertInvalid(context=16384,timeout=539)
        self.assertEqual(C.validate(dict(C.DEFAULT,context=16384,timeout=540),NONE)["timeout"],540)

    def test_types_and_unknown_strings(self):
        for edits in (
            dict(profile="bogus"),dict(profile=["stable"]),dict(profile={}),
            dict(model="/tmp/x.gguf"),dict(model=[]),dict(model=False),
            dict(context=True),dict(context="4096"),dict(max_tokens=True),
            dict(timeout=1.2),dict(temperature=True),dict(temperature=float('nan')),
            dict(temperature=float('inf')),dict(seed=False),dict(draft=[]),
            dict(thinking="false"),dict(unknown_control=1),
        ):
            with self.subTest(edits=edits):
                self.assertInvalid(**edits)

    def test_stable_controls_not_fake(self):
        for edits in (dict(temperature=.8),dict(top_p=.5),dict(top_k=25),
                      dict(seed=3),dict(repeat_penalty=1.1),dict(threads=4),
                      dict(draft="none"),dict(thinking=True)):
            self.assertInvalid(**edits)

    def test_nonstable_context_requires_verified_profile(self):
        for p in ("previous","original","quality","gpu"):
            self.assertInvalid(profile=p,context=8192)
            self.assertEqual(C.validate(dict(C.DEFAULT,profile=p),NONE)["context"],4096)

    def test_quality_features_gated_by_actual_probes(self):
        self.assertInvalid(profile="quality",temperature=.7)
        self.assertInvalid(profile="quality",thinking=True)
        s=C.validate(dict(C.DEFAULT,profile="quality",temperature=.7,
                          thinking=True,reasoning_budget=128,threads=4,draft="none"),YES)
        self.assertEqual(s["threads"],4)
        self.assertTrue(s["thinking"])
        p=next(x for x in C.profile_info(NONE) if x["id"]=="quality")
        self.assertFalse(p["thinking"])
        self.assertFalse(p["sampling"])
        self.assertNotIn("none",p["draftOptions"])

    def test_runtime_key_distinguishes_generation_settings(self):
        a=dict(C.DEFAULT)
        for k,v in (("max_tokens",33),("timeout",100),("reasoning_budget",200)):
            self.assertEqual(C.runtime_key(a),C.runtime_key(dict(a,**{k:v})))
        for k,v in (("context",8192),("profile","quality"),("thinking",True),("threads",4),("draft","none")):
            self.assertNotEqual(C.runtime_key(a),C.runtime_key(dict(a,**{k:v})))
        b=dict(a,profile="quality",thinking=True)
        self.assertNotEqual(C.runtime_key(b),C.runtime_key(dict(b,reasoning_budget=128)))


class CommandTests(unittest.TestCase):
    def backend(self, profile, **changes):
        from pathlib import Path
        fixtures=C.RuntimeSpec(Path('/runtime/backend'),Path('/runtime/cuda'),Path('/weights/target.gguf'),Path('/weights/assistant.gguf'),{k:Path('/modules')/(k+'.so') for k in C.EXPECTED})
        s=dict(C.DEFAULT,profile=profile,**changes)
        with patch.object(C,'RUNTIME',fixtures),patch.object(C,'verify_runtime',return_value={'verified':True}):
            return C.build_backend(s,YES,31415,'private-test-key')

    @staticmethod
    def arg(argv,k):
        return argv[argv.index(k)+1]

    def test_stable_16k_effective_args(self):
        a,e,b=self.backend("stable",context=16384)
        self.assertEqual(self.arg(a,"--host"),"127.0.0.1")
        self.assertEqual(self.arg(a,"--port"),"31415")
        self.assertEqual(self.arg(a,"--fit-ctx"),"16384")
        self.assertEqual(self.arg(a,"--ctx-size"),"16384")
        self.assertEqual(self.arg(a,"--ubatch-size"),"32")
        self.assertEqual(self.arg(a,"--threads"),"6")
        self.assertEqual(self.arg(a,"--cache-type-k"),"f16")
        self.assertEqual(self.arg(a,"--cache-type-v"),"f16")
        self.assertIn("--no-context-shift",a)
        self.assertIn("--no-webui",a)
        self.assertEqual(self.arg(a,"--api-key"),"private-test-key")
        self.assertNotIn("private-test-key",repr(b))
        self.assertEqual(b["context"],16384)
        self.assertEqual(b["ubatch"],32)
        self.assertFalse(b["thinking"])

    def test_quality_explicit_reasoning_threads_without_draft(self):
        a,e,b=self.backend("quality",thinking=True,reasoning_budget=128,threads=4,draft="none")
        self.assertNotIn("--logit-bias",a)
        self.assertEqual(self.arg(a,"--reasoning"),"on")
        self.assertEqual(self.arg(a,"--reasoning-budget"),"128")
        self.assertEqual(self.arg(a,"--threads"),"4")
        self.assertEqual(self.arg(a,"--cpu-mask"),"0xf")
        self.assertEqual(self.arg(a,"--spec-type"),"none")
        self.assertNotIn("--model-draft",a)
        self.assertEqual(e["LD_PRELOAD"],"")
        self.assertTrue(b["thinking"])

    def test_override_untrusted_environment(self):
        names={"LLAMA_ARG_CTX_SIZE":"999999","GGML_X":"bad","INKLING_X":"bad",
               "OMP_PROC_BIND":"bad","LD_PRELOAD":"/bad.so","HTTP_PROXY":"https://bad.invalid",
               "HTTPS_PROXY":"https://bad.invalid","ALL_PROXY":"http://x.invalid",
               "CUDA_VISIBLE_DEVICES":"false","PATH":"/bin"}
        with patch.dict(os.environ,names,clear=True):
            clean=C.env_for({"LD_PRELOAD":"/safe.so"})
        for k in names:
            if k not in ("PATH","LD_PRELOAD"):self.assertNotIn(k,clean)
        self.assertEqual(clean["LD_PRELOAD"],"/safe.so")
        self.assertEqual(clean["NO_PROXY"],"127.0.0.1,localhost")

    def test_actual_payload_fixed_stable(self):
        r=C.build_request([{"role":"user","content":"Test","reasoning":"Injected"}],dict(C.DEFAULT))
        self.assertEqual(r["temperature"],0)
        self.assertEqual(r["top_k"],40)
        self.assertEqual(r["reasoning_budget"],0)
        self.assertFalse(r["chat_template_kwargs"]["enable_thinking"])
        self.assertFalse(r["cache_prompt"])
        self.assertNotIn("reasoning",r["messages"][-1])

    def test_actual_payload_quality_sampler(self):
        s=dict(C.DEFAULT,profile="quality",temperature=.7,top_p=.8,top_k=19,seed=8,repeat_penalty=1.1)
        r=C.build_request([{"role":"user","content":"Test"}],s,stream=False)
        self.assertFalse(r["stream"])
        for k in C.SAMPLING_KEYS:self.assertEqual(r[k],s[k])
        self.assertEqual(r["reasoning_budget"],0)

    def test_bad_messages_and_generation_limits(self):
        for messages,limit in (([{"role":"bad","content":"x"}],1),
                              ([{"role":"user","content":["x"]}],1),
                              ([{"role":"user","content":"x"}],C.DEFAULT["max_tokens"]+1),
                              ([{"role":"user","content":"x"}],True)):
            with self.subTest(messages=messages,limit=limit):
                with self.assertRaises(C.InvalidSettings):
                    C.build_request(messages,dict(C.DEFAULT),max_tokens=limit)


if __name__=="__main__":
    unittest.main(verbosity=2)
