#!/usr/bin/env python3
"""Check real Volt HTTP UI in installed Chrome, on isolated synthetic stopped test data.
No model launch, no external browser traffic, no private history. Screens outside source tree.
"""
import argparse,asyncio,json,os,shutil,signal,subprocess,tempfile,time
from pathlib import Path
from base64 import b64decode
import aiohttp
ROOT=Path(__file__).resolve().parents[1]
BASE='http://127.0.0.1:8099'
async def main(out):
    out=out.resolve();assert not out.is_relative_to(ROOT);out.mkdir(mode=0o700,parents=True,exist_ok=True)
    exe=shutil.which('google-chrome-stable') or shutil.which('google-chrome')
    if not exe:raise RuntimeError('Google Chrome not installed')
    async with aiohttp.ClientSession(trust_env=False) as sess:
        async with sess.get(BASE+'/api/status') as r:status=await r.json()
        assert status['state']=='idle'
        async with sess.get(BASE+'/api/history') as r:h=(await r.json())['messages']
        # Never inspect arbitrary existing user history.
        assert len(h)==2 and h[0]['content']=='Ответь только числом: сколько будет 3*4?' and h[1]['role']=='assistant'
        with tempfile.TemporaryDirectory(prefix='volt-chrome-',ignore_cleanup_errors=True) as tmp:
            args=['--headless=new','--disable-gpu','--disable-extensions','--disable-sync','--disable-component-update','--disable-default-apps','--no-default-browser-check','--no-first-run','--disable-background-networking','--metrics-recording-only','--password-store=basic','--no-proxy-server','--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1','--window-size=1280,820','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0',f'--user-data-dir={tmp}',BASE+'/']
            with (out/'chrome.log').open('w') as log:
                proc=subprocess.Popen([exe,*args],stdout=log,stderr=log,start_new_session=True)
                try:
                    portfile=Path(tmp)/'DevToolsActivePort';deadline=time.monotonic()+15
                    while not portfile.exists():
                        if proc.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Chrome startup failure')
                        await asyncio.sleep(.2)
                    port=portfile.read_text().splitlines()[0]
                    async with sess.get(f'http://127.0.0.1:{port}/json/list') as resp:targets=await resp.json()
                    tab=next(t for t in targets if t['type']=='page' and t['url'].startswith(BASE))
                    async with sess.ws_connect(tab['webSocketDebuggerUrl']) as ws:
                        seq=0
                        async def call(method,params):
                            nonlocal seq
                            seq+=1;await ws.send_json({'id':seq,'method':method,'params':params})
                            while True:
                                x=await ws.receive_json(timeout=30)
                                if x.get('id')==seq:
                                    if 'error'in x:raise RuntimeError(x['error'])
                                    return x.get('result',{})
                        async def js(e):return (await call('Runtime.evaluate',{'expression':e,'returnByValue':True})).get('result',{}).get('value')
                        for _ in range(80):
                            q=await js("({title:document.title,label:document.querySelector('.brand h1')?.textContent||'',count:document.querySelectorAll('.msg').length,assistant:document.querySelector('.msg.assistant .msg-head')?.textContent||'',value:document.querySelector('.msg.assistant .msg-content')?.textContent||''})")
                            if q['count']==2:break
                            await asyncio.sleep(.15)
                        assert q['title'].startswith('Volt') and 'Volt'in q['label'] and 'Volt'in q['assistant'] and '12'in q['value']
                        report={'actual_HTTP':True,'brand':'Volt','synthetic_answer':'12','sizes':{}}
                        for label,w,h,mobile in [('desktop',1280,820,False),('portrait',412,915,True),('landscape',915,412,True)]:
                            await call('Emulation.setDeviceMetricsOverride',{'width':w,'height':h,'deviceScaleFactor':1,'mobile':mobile});await asyncio.sleep(.35)
                            sizes=await js('({w:innerWidth,scroll:document.documentElement.scrollWidth,h:innerHeight})');assert sizes['scroll']<=sizes['w']+1
                            pic=await call('Page.captureScreenshot',{'format':'png','fromSurface':True});(out/('volt-'+label+'.png')).write_bytes(b64decode(pic['data']));report['sizes'][label]=sizes
                        (out/'chrome-smoke.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
                finally:
                    try:os.killpg(proc.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    try:proc.wait(timeout=6)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();asyncio.run(main(a.out))
