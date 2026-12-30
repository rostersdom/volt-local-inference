#!/usr/bin/env python3
"""Independent localhost QA client; never starts a model without --live.

Default runs in-process, zero-hardware tests. --idle checks actual HTTP
control-plane on an already running, idle *isolated* studio instance.
--live deliberately starts/stops a model through that instance only.
"""
import argparse
import concurrent.futures
import ipaddress
import json
import math
import re
import sys
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from io import BytesIO

DEFAULTS = {
    "profile": "stable", "model": "gemma", "context": 4096,
    "thinking": False, "reasoning_budget": 64, "max_tokens": 2048,
    "timeout": 600, "temperature": 0.0, "top_p": .95, "top_k": 40,
    "seed": 42, "repeat_penalty": 1.0, "threads": 6, "draft": "mtp",
}
PROFILES = {"stable", "previous", "original", "quality", "gpu"}
STATE_FIELDS = {"state", "message", "backend", "telemetry", "metrics",
                "progress", "pending_restart"}
STATES = {"idle", "cooling", "loading", "ready", "generating", "stopping", "error"}


def require(cond, message):
    if not cond:
        raise AssertionError(message)


def validate_base(value):
    p = urllib.parse.urlsplit(value)
    require(p.scheme == "http" and p.hostname is not None, "Local HTTP URL required")
    require(not p.username and not p.password and not p.query and not p.fragment
            and p.path in ("", "/"), "Use a bare local HTTP origin")
    try:
        local = ipaddress.ip_address(p.hostname).is_loopback
    except ValueError:
        local = p.hostname == "localhost"
    require(local, "QA must never connect to external hosts")
    require(p.port is not None, "Explicit local port required")
    return value.rstrip("/")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class LocalAPI:
    def __init__(self, base):
        self.base = validate_base(base)
        # Proxy env vars and redirects cannot send QA inputs off-box.
        self.client = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect())

    def open(self, path, body=None, headers=None, timeout=20):
        require(path.startswith("/") and not path.startswith("//") and
                "://" not in path, "Unsafe API path")
        h = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            h["Content-Type"] = "application/json"
        if headers:
            h.update(headers)
        q = urllib.request.Request(self.base+path, data=data, headers=h)
        return self.client.open(q, timeout=timeout)

    def json(self, path, body=None, expected=200, headers=None, timeout=20):
        try:
            with self.open(path, body, headers, timeout) as r:
                code, payload = r.status, r.read()
        except urllib.error.HTTPError as e:
            code, payload = e.code, e.read()
        valid_codes = expected if isinstance(expected, tuple) else (expected,)
        require(code in valid_codes, f"{path}: HTTP {code}, expected {valid_codes}; {payload[:800]!r}")
        try:
            out = json.loads(payload)
        except Exception as e:
            raise AssertionError(f"{path}: non-JSON response {payload[:400]!r}") from e
        require(isinstance(out, dict), f"{path}: expected JSON object")
        return out


def parse_sse(lines):
    """Supports multiline data fields, CRLF, comments, terminal [DONE]."""
    data = []
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        line = line.rstrip("\r\n")
        if not line:
            if data:
                raw = "\n".join(data)
                data.clear()
                if raw == "[DONE]":
                    yield {"type": "_openai_done"}
                else:
                    yield json.loads(raw)
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:
        raw = "\n".join(data)
        yield {"type": "_openai_done"} if raw == "[DONE]" else json.loads(raw)


def stream_chat(api, question, timeout=180, on_delta=None):
    events = []
    with api.open("/api/chat", {"message": question},
                  headers={"Accept": "text/event-stream"}, timeout=timeout) as r:
        require("text/event-stream" in r.headers.get("Content-Type", ""),
                "Chat did not return SSE")
        for event in parse_sse(r):
            events.append(event)
            if event.get("type") == "delta" and on_delta:
                on_delta(event)
            if event.get("type") in ("done", "error"):
                break
    return events


def summarize_chat(events, allow_error=False):
    require(bool(events), "Empty SSE stream")
    kinds = [e.get("type") for e in events]
    require(all(k in {"delta","reasoning","metrics","done","error","status"}
                for k in kinds), f"Unknown SSE event types: {kinds}")
    text = "".join(str(e.get("content", "")) for e in events if e.get("type")=="delta")
    reasoning = "".join(str(e.get("content", "")) for e in events if e.get("type")=="reasoning")
    errors = [e.get("error", e.get("message")) for e in events if e.get("type")=="error"]
    if not allow_error:
        require(not errors, f"Chat stream returned error: {errors}")
        require("done" in kinds, "Stream ended without done")
        require(bool(text.strip()), "Empty assistant answer")
        require(not reasoning, "Reasoning unexpectedly visible in stable mode")
    metrics = [e.get("metrics") for e in events if e.get("type")=="metrics"]
    return {"text":text,"reasoning":reasoning,"errors":errors,"types":kinds,
            "metrics":next((m for m in reversed(metrics) if isinstance(m,dict)),None)}


def check_metrics(m, context, cap):
    require(isinstance(m, dict), "No inference metrics object")
    for k in ("prompt_n", "predicted_n", "prompt_per_second", "predicted_per_second",
              "prompt_ms", "predicted_ms"):
        v = m.get(k)
        require(isinstance(v, (int,float)) and not isinstance(v,bool) and math.isfinite(v)
                and v >= 0, f"Invalid actual timing {k}={v!r}")
    require(m["prompt_n"] > 0 and m["predicted_n"] > 0, "No actual token accounting")
    require(m["predicted_n"] <= cap+1, f"Generation overshot cap: {m}")
    require(m["prompt_n"] + m["predicted_n"] <= context+1,
            f"Reported context overflow {m}")
    if m.get("context") is not None:
        require(m["context"] == context, "Wrong effective context")
    if m.get("cache_n") is not None:
        require(isinstance(m["cache_n"], (int,float)) and
                0 <= m["cache_n"] <= context, "Invalid cache usage")
    require(m.get("finish") in (None, "stop", "length"), f"Unexpected finish: {m}")
    if m["prompt_ms"] > 0:
        computed = 1000*m["prompt_n"]/m["prompt_ms"]
        require(abs(computed-m["prompt_per_second"]) <= max(2,computed*.10),
                f"Inconsistent prompt timing {m}")
    if m["predicted_ms"] > 0 and m["predicted_n"] >= 4:
        # llama.cpp reports either emitted-token count or intervals n-1.
        ways = [1000*(m["predicted_n"]-x)/m["predicted_ms"] for x in (0,1)]
        require(min(abs(m["predicted_per_second"]-v) for v in ways)
                <= max(3,max(ways)*.12), f"Inconsistent decode timing {m}")


def status(api):
    s = api.json("/api/status")
    require(STATE_FIELDS <= s.keys(), f"Status fields missing: {STATE_FIELDS-s.keys()}")
    require(s["state"] in STATES, f"Unknown state {s['state']!r}")
    return s


def wait_state(api, expected, timeout=300, predicate=None):
    deadline=time.monotonic()+timeout
    seen=[]
    while time.monotonic()<deadline:
        s=status(api)
        if not seen or seen[-1]!=s["state"]:
            seen.append(s["state"])
        if s["state"] in expected and (predicate is None or predicate(s)):
            return s, seen
        if s["state"]=="error":
            raise AssertionError(f"Backend error waiting for {expected}: {s.get('message')}")
        time.sleep(.35)
    raise AssertionError(f"Timed out waiting for {expected}; observed states {seen}")


def settings(api):
    r=api.json("/api/settings")
    require(isinstance(r.get("settings"),dict), "Missing settings wrapper")
    require(DEFAULTS.keys() <= r["settings"].keys(), "Settings fields missing")
    return r


def save(api, base, **edits):
    candidate=dict(base,**edits)
    r=api.json("/api/settings",candidate,expected=(200,201))
    require(isinstance(r.get("settings"),dict), "Missing settings after save")
    for k,v in edits.items():
        require(r["settings"].get(k)==v,f"Setting {k} ignored: {r['settings'].get(k)!r}")
    require(settings(api)["settings"]==r["settings"],"GET did not reflect POST")
    return r


def invalid(api, base, **edits):
    prev=settings(api)["settings"]
    result=api.json("/api/settings",dict(base,**edits),expected=400)
    require(bool(result.get("error")),"Invalid-config error message missing")
    require(settings(api)["settings"]==prev,f"Invalid config mutated persisted state: {edits}")


def fixed_or_rejected(api, base, **edits):
    prev=settings(api)["settings"]
    r=api.json("/api/settings",dict(base,**edits),expected=(200,400))
    new=settings(api)["settings"]
    require(new==prev and all(new[k]==base[k] for k in edits),
            f"Fixed stable control silently changed: {edits}; {r}")


def capabilities(api):
    cap=api.json("/api/capabilities")
    require({"models","profiles","contextMax"} <= cap.keys(),"Capabilities incomplete")
    require(isinstance(cap["models"],list) and isinstance(cap["profiles"],list), "Invalid capabilities")
    ids={x.get("id") for x in cap["profiles"] if isinstance(x,dict)}
    require(PROFILES <= ids,f"Profiles missing: {PROFILES-ids}")
    mids={x.get("id") for x in cap["models"] if isinstance(x,dict)}
    require("gemma" in mids,"Authorized model absent")
    require(cap["contextMax"]==16384,"Context maximum differs from measured safe cap")
    return cap


def idle_checks(api):
    report=[]
    original=settings(api)["settings"].copy()
    require(status(api)["state"]=="idle","Use isolated idle studio; refusing mutation while model active")
    cap=capabilities(api)
    try:
        base=save(api, dict(original,**DEFAULTS))["settings"]
        for edits in (
            {"profile":"invalid-profile"}, {"profile":["stable"]}, {"profile":{}},
            {"model":"/tmp/unauthorized.gguf"}, {"unknown_runtime_flag":1},
            {"context":24576}, {"context":4097}, {"context":-4096},
            {"context":"8192"}, {"max_tokens":0}, {"max_tokens":-1},
            {"timeout":0}, {"temperature":float("nan")}, {"thinking":True}, {"profile":"quality","context":8192},
        ):
            invalid(api,base,**edits)
        # Deterministic accelerated mode must never accept pretend sliders.
        for edits in ({"temperature":0.8},{"top_k":12},{"threads":12},
                      {"draft":"none"}):
            fixed_or_rejected(api,base,**edits)
        report.append("invalid inputs rejected without mutating state")
        for ctx in (6144,8192,16384):
            save(api,base,context=ctx,max_tokens=256)
            require(status(api)["state"]=="idle","Saving context unexpectedly started a model")
        report.append("4K/6K/8K/16K persisted config; context edit does not start backend")
        # Use a valid advertised quality profile; user-facing sampling supported.
        quality=next(p for p in cap["profiles"] if p["id"]=="quality")
        if quality.get("sampling") is True:
            save(api,base,profile="quality",temperature=.7,top_p=.8,top_k=20,
                 repeat_penalty=1.1,seed=19)
            report.append("quality sampling settings survive save + read")
        # Reject untrusted browser origin and Host before state mutation.
        for headers,label in [({"Origin":"https://untrusted.invalid"},"Origin"),
                              ({"Host":"untrusted.invalid"},"Host")]:
            try:
                api.json("/api/settings", base, expected=(400,403,421),headers=headers)
                report.append(f"foreign {label} rejected")
            except AssertionError as e:
                report.append(f"FAIL security: {e}")
        require(not any(x.startswith("FAIL") for x in report), "; ".join(report))
        h=api.json("/api/history")
        require(isinstance(h.get("messages"),list),"History response invalid")
        models=api.json("/v1/models")
        require(isinstance(models.get("data"),list) and models["data"],"OpenAI models list missing")
        report.append("history and OpenAI model listing available while idle")
    finally:
        save(api,original)
    return report


def live_checks(api,restart_context):
    original=settings(api)["settings"].copy()
    require(status(api)["state"]=="idle","Use a fresh isolated idle studio")
    require(api.json("/api/history")["messages"]==[],
            "QA refuses to modify nonempty history; launch isolated data directory")
    report={"answers":[],"states":[],"metrics":[]}
    started=False
    cap=96
    try:
        base=save(api,dict(original,**DEFAULTS),max_tokens=cap)["settings"]
        # Explicit user-approved --live flag required to reach this point.
        started=True # Prior state was idle, and timeout on the POST can still start a process.
        api.json("/api/start",{},expected=(200,202))
        s,seq=wait_state(api,{"ready"},240)
        report["states"].append(seq)
        b=s.get("backend") or {}
        require(b.get("profile")=="stable","Wrong effective backend profile")
        require(b.get("context")==4096,"Backend did not apply effective 4K context")
        if b.get("cpu_threads") is not None:
            require(b["cpu_threads"]==6,"Stable CPU execution not six physical workers")
        if b.get("ubatch") is not None:
            require(b["ubatch"]==64,"Stable 4K ubatch differs from measured profile")
        if b.get("kv_type") is not None:
            require("f16" in str(b["kv_type"]).lower(),"Unexpected KV type")
        # A duplicate start must not spawn a second native job.
        response=api.json("/api/start",{},expected=(200,202,409))
        require(status(api)["state"]=="ready","Duplicate start changed ready state")
        require(api.json("/api/history")["messages"]==[],"Synthetic history not empty")
        prompts=[
            ("Посчитай (82-58)*3. Ответь только числом.",lambda x: bool(re.search(r"(?<!\d)72(?!\d)",x))),
            ("What is the capital city of France? Reply with the city only.",lambda x:"paris" in x.lower()),
            ("Copy these digits exactly, no commentary: 376285",lambda x:"376285" in x),
        ]
        for q,pred in prompts:
            ev=stream_chat(api,q,timeout=180)
            ans=summarize_chat(ev)
            require(pred(ans["text"]),f"Wrong basic answer {q!r}: {ans['text']!r}")
            s,_=wait_state(api,{"ready"},12)
            m=ans["metrics"] or s.get("metrics")
            check_metrics(m,4096,cap)
            report["answers"].append({"question":q,"answer":ans["text"]})
            report["metrics"].append(m)
        h=api.json("/api/history")["messages"]
        require(len(h)>=6,"Studio did not preserve turns")
        for q,_ in prompts:
            require(any(m.get("role")=="user" and q in m.get("content","") for m in h),
                    f"History lost input {q!r}")
        # Dynamic generation cap changes without backend restart.
        save(api,base,max_tokens=40)
        require(status(api)["state"]=="ready","Generation-only edits restarted backend")
        require(settings(api).get("restart_required") is not True,
                "Generation-only edit incorrectly requires restart")
        # Local OpenAI-compatible non-streaming endpoint.
        model=api.json("/v1/models")["data"][0]["id"]
        comp=api.json("/v1/chat/completions",
            {"model":model,"messages":[{"role":"user","content":"Answer only the number: 9 times 8"}],
             "max_tokens":24,"stream":False},timeout=180)
        require("72" in comp["choices"][0]["message"]["content"],"OpenAI endpoint incorrect")
        report["openai_compat"]=True

        # Cancel a long request while generating; don't claim success if we
        # missed the live window. The supervisor must prove backend ready.
        save(api,base,max_tokens=768)
        pool=concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            future=pool.submit(stream_chat,api,
                "Запиши числа от 1 до 500 последовательно, каждое отдельной строкой. Не останавливайся раньше 500.",180)
            deadline=time.monotonic()+25
            while time.monotonic()<deadline and not future.done():
                if status(api)["state"]=="generating":
                    api.json("/api/cancel",{},expected=(200,202,409))
                    break
                time.sleep(.08)
            else:
                raise AssertionError("Cancellation window was not observed")
            try:
                ev=future.result(timeout=45)
                report["cancel_event_types"]=[x.get("type") for x in ev]
            except (urllib.error.URLError,ConnectionError) as e:
                report["cancel_disconnect"]=type(e).__name__
        finally:
            pool.shutdown(wait=False,cancel_futures=True)
        s,seq=wait_state(api,{"ready","idle"},30)
        report["states"].append(seq)
        if s["state"]=="idle":
            # Safe fallback: the controller could not prove an idle upstream slot.
            # Do not relabel this as in-place cancel; deliberately start a fresh model.
            report["cancel_disposition"]="safe_stop_requires_start"
            api.json("/api/start",{},expected=(200,202))
            s,seq=wait_state(api,{"ready"},240)
            report["states"].append(seq)
        else:
            report["cancel_disposition"]="in_place_ready"
        # Verify the next actual answer, whether the same slot was proven idle
        # or the old owned backend was safely replaced.
        save(api,base,max_tokens=40)
        ans=summarize_chat(stream_chat(api,"Ответь одним числом: семь плюс пять.",180))
        require("12" in ans["text"],"Post-cancel native slot not functioning")
        wait_state(api,{"ready"},10)
        report["cancel_recovery"]=True

        changed=save(api,base,context=restart_context,max_tokens=40)
        require(changed.get("restart_required") is True,
                "Runtime context edit did not request restart")
        s=status(api)
        require(s.get("pending_restart") is True,"Status does not report restart pending")
        require((s.get("backend") or {}).get("context")==4096,
                "Settings falsely claimed changed context before restart")
        api.json("/api/restart",{},expected=(200,202))
        s,seq=wait_state(api,{"ready"},240,predicate=lambda x:(x.get("backend") or {}).get("context")==restart_context)
        report["states"].append(seq)
        b=s.get("backend") or {}
        require(b.get("context")==restart_context,"Restart failed to apply context")
        if b.get("ubatch") is not None:
            require(b["ubatch"]==32,"Long context must use validated ubatch32")
        require(not s.get("pending_restart"),"Restart pending remained after apply")
        ans=summarize_chat(stream_chat(api,"Ответь только: сколько будет 3*4?",180))
        require("12" in ans["text"],"Restarted backend not answering")
        check_metrics(ans["metrics"] or status(api).get("metrics"),restart_context,40)
        report["restart_context"]=restart_context
        api.json("/api/stop",{},expected=(200,202))
        s,seq=wait_state(api,{"idle"},35)
        report["states"].append(seq)
        started=False
        report["status_after_stop"]=s["state"]
    finally:
        if started:
            try:
                api.json("/api/cancel",{},expected=(200,202,400,409))
            except Exception:
                pass
            try:
                api.json("/api/stop",{},expected=(200,202,400,409))
                wait_state(api,{"idle","error"},35)
            except Exception as exc:
                print("CLEANUP needs operator check:",exc,file=sys.stderr)
        if status(api)["state"]=="idle":
            save(api,original)
            # Clear only synthetic turns; preflight required truly empty history.
            api.json("/api/new-chat",{},expected=(200,202))
            require(api.json("/api/history")["messages"]==[],"Synthetic history not cleared")
    return report


class OfflineTests(unittest.TestCase):
    def test_sse_chunking(self):
        items=list(parse_sse(BytesIO(
            b': ping\r\n\r\ndata: {"type":"delta",\r\ndata: "content":"abc"}\r\n\r\n'
            b'data: {"type":"done","message":"abc"}\n\ndata: [DONE]\n\n')))
        self.assertEqual(items[0],{"type":"delta","content":"abc"})
        self.assertEqual(items[1]["type"],"done")
        self.assertEqual(items[2]["type"],"_openai_done")
    def test_no_external(self):
        for url in ("http://example.test:8098","https://127.0.0.1:8098",
                    "http://127.0.0.1:8098@evil.invalid:80",
                    "http://127.0.0.1:8098/path","http://192.168.1.1:8098"):
            with self.assertRaises(AssertionError):validate_base(url)
        self.assertEqual(validate_base("http://127.0.0.1:8098/"),"http://127.0.0.1:8098")
    def test_metrics_and_bad_metrics(self):
        m={"prompt_n":64,"predicted_n":10,"prompt_ms":1000,
           "predicted_ms":200,"prompt_per_second":64,"predicted_per_second":45,
           "context":4096,"cache_n":0,"finish":"stop"}
        check_metrics(m,4096,96)
        for k,v in (("predicted_per_second",9000),("context",8192),("prompt_n",8192),("predicted_n",200)):
            with self.assertRaises(AssertionError):check_metrics(dict(m,**{k:v}),4096,96)
    def test_stream_errors(self):
        good=[{"type":"delta","content":"72"},{"type":"done","message":"72"}]
        self.assertEqual(summarize_chat(good)["text"],"72")
        for bad in ([{"type":"error","error":"backend dead"}],
                    [{"type":"delta","content":"partial"}],
                    [{"type":"reasoning","content":"hidden"},{"type":"done"}]):
            with self.assertRaises(AssertionError):summarize_chat(bad)
    def test_history_contract(self):
        self.assertEqual(DEFAULTS["profile"],"stable")
        self.assertEqual(DEFAULTS["thinking"],False)
        self.assertEqual(DEFAULTS["draft"],"mtp")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--idle",action="store_true",help="Local actual HTTP tests, no model start")
    mode.add_argument("--live",action="store_true",help="Explicitly start model in isolated empty studio")
    mode.add_argument("--snapshot",action="store_true",help="Print current settings for persistence check")
    ap.add_argument("--base",default="http://127.0.0.1:8098")
    ap.add_argument("--restart-context",type=int,choices=(8192,16384),default=8192)
    args=ap.parse_args()
    if not(args.idle or args.live or args.snapshot):
        unittest.main(argv=[sys.argv[0]],verbosity=2)
        return
    api=LocalAPI(args.base)
    if args.snapshot:
        result=settings(api)["settings"]
    elif args.idle:
        result={"idle_checks":idle_checks(api)}
    else:
        result=live_checks(api,args.restart_context)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":
    main()
