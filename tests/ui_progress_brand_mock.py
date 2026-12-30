"""Synthetic isolated Volt UI check: no GGUF, no real server/history, loopback only."""
import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile

from aiohttp import web, ClientSession

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
SETTINGS = {
    "profile":"stable","model":"gemma","context":4096,"thinking":False,
    "reasoning_budget":64,"max_tokens":2048,"timeout":600,"temperature":0,
    "top_p":.95,"top_k":40,"seed":42,"repeat_penalty":1,"threads":6,"draft":"mtp",
}
CAPS = {
    "models":[{"id":"gemma","label":"Gemma mock","path":"/synthetic/test.gguf"}],
    "profiles":[{"id":"stable","label":"Stable Max","description":"Mock",
                 "contexts":[4096,8192,16384],"contextMax":16384,
                 "sampling":False,"thinking":False,"threadOptions":[6],"draftOptions":["mtp"]}],
    "contextMax":16384,
}
STATUS = {
    "state":"ready","message":"Готов","backend":{"name":"Pinned native llama.cpp mock","profile":"stable","context":4096},
    "telemetry":{"cpu_c":60},"metrics":{"finish":"length","prompt_n":32,"predicted_n":512,"context":4096,"predicted_per_second":71.2},
    "progress":None,"pending_restart":False,
}
IDENT = "1234567890abcdef"
PREFIX = "<!doctype html>\n<body>"
SUFFIX = "<p>OK</p></body>"
MESSAGES = [
    {"role":"user","content":"Создай HTML"},
    {"role":"assistant","content":PREFIX,"turn_id":IDENT,"finish_reason":"length","output_limit":512,"limit_kind":"setting"},
]

async def main():
    first = asyncio.Event()
    finish = asyncio.Event()
    second_first = asyncio.Event()
    second_finish = asyncio.Event()
    calls = []

    async def write(response, event):
        await response.write(("data: "+json.dumps(event,ensure_ascii=False)+"\n\n").encode())

    async def route(req):
        path = req.path
        calls.append((req.method,path))
        if path == "/":
            return web.FileResponse(WEB/"index.html")
        if path in ("/styles.css","/app.js"):
            return web.FileResponse(WEB/path[1:])
        if path == "/api/capabilities":
            return web.json_response(CAPS)
        if path == "/api/settings":
            return web.json_response({"settings":SETTINGS,"effective":SETTINGS,"running":True,"restart_required":False})
        if path == "/api/status":
            return web.json_response(STATUS)
        if path == "/api/history":
            return web.json_response({"messages":MESSAGES})
        if path == "/api/continue":
            assert await req.json() == {"turn_id":IDENT}
            STATUS.update(state="generating",message="Обработка",progress={"tokens":0,"total":1050})
            response=web.StreamResponse(headers={"Content-Type":"text/event-stream; charset=utf-8"})
            await response.prepare(req)
            await write(response,{"type":"status","message":"Обработка","turn_id":IDENT,"output_limit":2048})
            await first.wait()
            await write(response,{"type":"delta","content":SUFFIX})
            await finish.wait()
            MESSAGES[-1].update(content=PREFIX+SUFFIX,finish_reason="stop")
            STATUS.update(state="ready",message="Готов",progress=None)
            await write(response,{"type":"done","message":"Ответ завершён.","finish_reason":"stop","turn_id":IDENT})
            await response.write_eof()
            return response
        if path == "/api/chat":
            msg=(await req.json())["message"]
            STATUS.update(state="generating",message="Обработка",progress={"tokens":None,"total":120})
            response=web.StreamResponse(headers={"Content-Type":"text/event-stream; charset=utf-8"})
            await response.prepare(req)
            await write(response,{"type":"status","message":"Обработка","turn_id":"abcdef0123456789","output_limit":96})
            await second_first.wait()
            await write(response,{"type":"reasoning","content":"Synthetic reasoning."})
            await second_finish.wait()
            await write(response,{"type":"delta","content":"Готово."})
            MESSAGES.extend([{"role":"user","content":msg},{"role":"assistant","content":"Готово.","reasoning":"Synthetic reasoning.",
                           "finish_reason":"stop","turn_id":"abcdef0123456789"}])
            STATUS.update(state="ready",message="Готов",progress=None)
            await write(response,{"type":"done","message":"Ответ завершён.","finish_reason":"stop","turn_id":"abcdef0123456789"})
            await response.write_eof()
            return response
        return web.Response(status=404)

    app=web.Application()
    app.router.add_route("*","/{tail:.*}",route)
    runner=web.AppRunner(app)
    await runner.setup()
    site=web.TCPSite(runner,"127.0.0.1",0)
    await site.start()
    port=site._server.sockets[0].getsockname()[1]
    result={}
    try:
        # Own profile and process group, no existing browser tab/profile.
        with tempfile.TemporaryDirectory(dir=ROOT/"tests",prefix=".volt-mock-") as tmp:
            env={k:v for k,v in os.environ.items() if not k.lower().endswith("_proxy")}
            env["NO_PROXY"]="localhost,127.0.0.1"
            args=["/opt/google/chrome/google-chrome","--headless","--disable-gpu",
                  "--disable-background-networking","--disable-sync","--disable-component-update",
                  "--no-first-run","--no-default-browser-check","--no-proxy-server",
                  "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost",
                  "--remote-debugging-address=127.0.0.1","--remote-debugging-port=0",
                  "--user-data-dir="+tmp,"about:blank"]
            proc=await asyncio.create_subprocess_exec(*args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=env,start_new_session=True)
            try:
                f=Path(tmp,"DevToolsActivePort")
                for _ in range(60):
                    if f.is_file():break
                    await asyncio.sleep(.05)
                dp=int(f.read_text().splitlines()[0])
                async with ClientSession(trust_env=False) as client:
                    async with client.get(f"http://127.0.0.1:{dp}/json/list") as response:
                        target=next(t for t in await response.json() if t["type"]=="page")
                    async with client.ws_connect(target["webSocketDebuggerUrl"]) as ws:
                        seq=0
                        async def cmd(method,params=None):
                            nonlocal seq
                            seq+=1
                            ident=seq
                            await ws.send_json({"id":ident,"method":method,"params":params or {}})
                            while True:
                                event=await asyncio.wait_for(ws.receive_json(),5)
                                if event.get("id")==ident:
                                    if "error"in event:raise RuntimeError(event["error"])
                                    return event.get("result",{})
                        async def ev(js):
                            value=await cmd("Runtime.evaluate",{"expression":js,"returnByValue":True})
                            if "exceptionDetails"in value:raise RuntimeError(value["exceptionDetails"])
                            return value["result"].get("value")
                        async def until(js):
                            for _ in range(160):
                                if await ev(js):return
                                await asyncio.sleep(.05)
                            raise AssertionError(js)
                        async def viewport(width,height,mobile):
                            await cmd("Emulation.setDeviceMetricsOverride",{"width":width,"height":height,"deviceScaleFactor":1,"mobile":mobile})
                            await asyncio.sleep(.12)
                            return await ev("({width:innerWidth,height:innerHeight,documentWidth:document.documentElement.scrollWidth})")

                        await cmd("Page.enable")
                        await cmd("Runtime.enable")
                        await cmd("Page.navigate",{"url":f"http://127.0.0.1:{port}/"})
                        await until("document.getElementById('stateLabel')?.textContent==='Готов'&&document.querySelector('.msg-finish')?.dataset.finish==='length'")
                        assert await ev("document.title.startsWith('Volt')&&document.querySelector('.brand p').textContent==='LOCAL INFERENCE'&&document.querySelector('.msg.assistant .avatar').textContent==='V'&&document.querySelector('.msg.assistant .msg-head').textContent.includes('Volt')")
                        result["brand"]="Volt title, strapline, assistant avatar and message label"
                        result["desktop"]=await viewport(1440,900,False)
                        assert result["desktop"]["documentWidth"]<=1440
                        result["portrait"]=await viewport(412,915,True)
                        assert result["portrait"]["documentWidth"]<=412
                        await ev("document.querySelector('[data-tab=settings]').click()")
                        result["landscape"]=await viewport(915,412,True)
                        assert result["landscape"]["documentWidth"]<=915
                        assert await ev("document.querySelector('.settings-footer').getBoundingClientRect().bottom<=innerHeight+1&&document.querySelector('#settingsPanel .panel-scroll').clientHeight>0")
                        await ev("document.querySelector('[data-tab=chat]').click();document.querySelector('.continue-btn').click()")
                        await until("!document.getElementById('progressRow').hidden&&!document.getElementById('promptProgress').hasAttribute('value')")
                        assert await ev("document.getElementById('progressLabel').textContent.includes('прогресс не сообщён')&&document.getElementById('metricStage').textContent==='Предыдущий замер'")
                        result["zero_progress"]="indeterminate, honest total and previous-rate label"
                        STATUS["progress"]["tokens"]=512
                        await until("document.getElementById('promptProgress').getAttribute('value')==='512'")
                        result["reported_progress"]="determinate exactly 512/1050"
                        STATUS["progress"]["tokens"]=0
                        first.set()
                        await until("document.getElementById('progressRow').hidden&&document.getElementById('composerStatus').textContent.includes('Генерирую ответ')&&document.getElementById('composerStatus').textContent.includes('2')")
                        before=calls.count(("GET","/api/status"))
                        await asyncio.sleep(1.9)
                        assert calls.count(("GET","/api/status"))>before
                        assert await ev("document.getElementById('progressRow').hidden&&document.getElementById('composerStatus').textContent.includes('Генерирую ответ')")
                        result["delta"]="prefill hidden after actual delta, stale 0-status poll cannot repaint, cap displayed"
                        finish.set()
                        await until("document.querySelector('.msg-finish')?.dataset.finish==='stop'&&!document.querySelector('.msg.streaming')")
                        assert await ev("document.querySelectorAll('.msg').length===2&&document.querySelector('.msg.assistant .msg-content').textContent==="+json.dumps(PREFIX+SUFFIX)+"&&document.querySelector('.continue-btn').hidden")
                        result["continue"]="same bubble, prefix exact, explicit stop"
                        await ev("let input=document.getElementById('message');input.value='Synthetic';input.dispatchEvent(new Event('input',{bubbles:true}));document.getElementById('sendBtn').click()")
                        await until("!document.getElementById('progressRow').hidden&&!document.getElementById('promptProgress').hasAttribute('value')")
                        second_first.set()
                        await until("document.getElementById('progressRow').hidden&&document.getElementById('composerStatus').textContent.includes('Генерирую ответ')&&document.getElementById('composerStatus').textContent.includes('96')")
                        result["reasoning"]="first reasoning also hides unknown prefill, actual cap displayed"
                        second_finish.set()
                        await until("document.querySelector('.msg.assistant:last-of-type .msg-finish')?.dataset.finish==='stop'&&!document.querySelector('.msg.streaming')")
                        await until("document.querySelectorAll('.msg').length===4&&document.querySelector('.msg.assistant:last-of-type .msg-content').textContent==='Готово.'")
                        # History fetch has finished before Chrome closes.
                        await asyncio.sleep(.15)
                        print(json.dumps({"pass":True,**result},ensure_ascii=False))
            finally:
                if proc.returncode is None:
                    try:os.killpg(proc.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    try:await asyncio.wait_for(proc.wait(),3)
                    except asyncio.TimeoutError:
                        try:os.killpg(proc.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                        await proc.wait()
    finally:
        first.set();finish.set();second_first.set();second_finish.set()
        await runner.cleanup()

if __name__=="__main__":
    asyncio.run(main())
