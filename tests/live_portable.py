#!/usr/bin/env python3
"""Explicit, synthetic live verification. Use only a separate idle/empty test data dir.
Never writes release tree; never executes generated content; requires operator's --live.
"""
import argparse,ast,json,math,re,subprocess,tempfile,time,threading,statistics,concurrent.futures
from pathlib import Path
from html.parser import HTMLParser
from e2e import LocalAPI,parse_sse,wait_state,check_metrics

def main():
 p=argparse.ArgumentParser();p.add_argument('--live',action='store_true',required=True);p.add_argument('--base',default='http://127.0.0.1:8099');p.add_argument('--out',type=Path,required=True);p.add_argument('--already-ready-isolated',action='store_true');a=p.parse_args()
 assert a.out.resolve().is_file() is False and not a.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]);api=LocalAPI(a.base);initial=api.json('/api/status');assert initial['state'] in (('ready',) if a.already_ready_isolated else ('idle',));assert api.json('/api/history')['messages']==[]
 r={'tests':[],'telemetry':[]};stopevent=threading.Event()
 def telemetry():
  while not stopevent.wait(.5):
   try:
    x=api.json('/api/status',timeout=2);r['telemetry'].append(x.get('telemetry',{}))
   except Exception:pass
 th=threading.Thread(target=telemetry,daemon=True);th.start()
 def save():a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2))
 def settings(**changes):
  s=api.json('/api/settings')['settings'];s.update(changes);return api.json('/api/settings',s)
 def stream(path,body,on_delta=None):
  events=[]
  with api.open(path,body,headers={'Accept':'text/event-stream'},timeout=240) as f:
   for e in parse_sse(f):
    events.append(e)
    if on_delta and e.get('type')=='delta':on_delta(e)
  text=''.join(e.get('content','') for e in events if e.get('type')=='delta');m=next((e.get('metrics') for e in reversed(events) if e.get('type')=='metrics'),None);end=next((e for e in reversed(events) if e.get('type') in ('done','error')),None)
  assert not any(e.get('type')=='reasoning' for e in events)
  print(path,end and end.get('finish_reason'),m and m.get('predicted_n'),m and round(m.get('predicted_per_second') or 0,2),flush=True)
  return {'text':text,'metrics':m,'terminal':end,'status':next((e for e in events if e.get('type')=='status'),None)}
 def chat(q,cap=256):
  s=settings(max_tokens=cap);assert not s['restart_required'];api.json('/api/new-chat',{});v=stream('/api/chat',{'message':q});assert v['terminal']['type']=='done';m=v['metrics'];check_metrics(m,api.json('/api/status')['backend']['context'],cap);return v
 def html(s):
  class H(HTMLParser):
   def __init__(self):super().__init__(convert_charrefs=False);self.starts=[];self.ends=[];self.js=[];self.inscript=False
   def handle_starttag(self,t,a):self.starts.append(t);self.inscript=t=='script' or self.inscript
   def handle_endtag(self,t):self.ends.append(t);self.inscript=False if t=='script' else self.inscript
   def handle_data(self,d):
    if self.inscript:self.js.append(d)
  h=H();text=re.sub(r'^\s*```(?:html)?\s*|\s*```\s*$','',s.strip(),flags=re.I);h.feed(text)
  d={'doctype':bool(re.search(r'<!doctype\s+html',text,re.I)),'html':h.starts.count('html')==1 and h.ends.count('html')==1,'body':'body' in h.starts and 'body' in h.ends,'script':'script' in h.starts and 'script' in h.ends,'button':'button' in h.starts,'js_syntax':False}
  if h.js:
   with tempfile.NamedTemporaryFile(mode='w',suffix='.js') as f:f.write('\n'.join(h.js));f.flush();d['js_syntax']=subprocess.run(['node','--check',f.name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10).returncode==0
  d['complete_structure_and_syntax']=all(d.values());return d
 try:
  if not a.already_ready_isolated:settings(profile='stable',context=8192,max_tokens=2048);api.json('/api/start',{});wait_state(api,{'ready'},320)
  b=api.json('/api/status')['backend'];assert b['profile']=='stable' and b['allocated_context']==8192 and b['ubatch']==32 and b['kv_type']=='f16';r['effective']={k:b[k] for k in ('profile','context','ubatch','allocated_context','kv_type','approximate')}
  cases=[('math','Посчитай (82-58)*3. Ответь только числом.',lambda s:'72' in s),('english','What is the capital of France? Reply with the city only.',lambda s:'paris' in s.lower()),('digits','Copy these digits exactly, no commentary: 376285',lambda s:'376285' in s),('russian prose','Объясни в 5 содержательных предложениях, почему меняются времена года.',lambda s:len(s)>150),('english prose','Explain how a rechargeable battery works in 5 sentences, use simple English.',lambda s:len(s)>150),('code','Write Python function add(a,b) returning sum, with type annotations. Output code only.',lambda s:'def add' in s and 'return' in s),('json','Return only a JSON object with integer score 42 and boolean ready true.',lambda s:'42' in s and 'true' in s.lower())]
  for name,q,verify in cases:
   v=chat(q);v.update(test=name,quality_check=bool(verify(v['text'])));r['tests'].append(v);save()
  # Actual 512 cap followed by explicit same-turn continuation, not a speed sample.
  v=chat('Напиши 120 пронумерованных коротких советов для ухода за комнатными растениями. Не прекращай до списка из 120 разных советов.',512);assert v['metrics']['predicted_n']==512 and v['terminal']['finish_reason']=='length'
  h=api.json('/api/history')['messages'];prefix=h[-1]['content'];tid=h[-1]['turn_id'];assert len(h)==2 and h[-1]['finish_reason']=='length';settings(max_tokens=256);cont=stream('/api/continue',{'turn_id':tid});new=api.json('/api/history')['messages'];assert cont['terminal']['type']=='done' and len(new)==2 and new[-1]['content']==prefix+cont['text'] and new[-1]['turn_id']==tid;r['tests']+=[dict(v,test='length512'),dict(cont,test='continue_same_turn',prefix_preserved=True)];save()
  # Real OpenAI-compatible nonstreaming request, no persisted new chat.
  ans=api.json('/v1/chat/completions',{'model':'gemma','messages':[{'role':'user','content':'Answer just the number: 9 times 8'}],'max_tokens':24,'stream':False},timeout=120);assert '72'in ans['choices'][0]['message']['content'];r['openai_api']=True
  api.json('/api/new-chat',{});settings(max_tokens=1024)
  cancels=[];n=[0]
  def on_delta(e):
   n[0]+=len(e.get('content',''))
   if n[0]>120 and not cancels:
    t=threading.Thread(target=lambda:api.json('/api/cancel',{}),daemon=True);cancels.append(t);t.start()
  v=stream('/api/chat',{'message':'Напиши 100 разнообразных предложений о лесных животных.'},on_delta);[t.join(timeout=15) for t in cancels];wait_state(api,{'ready'},30);assert v['terminal']['finish_reason']=='cancelled';h=api.json('/api/history')['messages'];assert h[-1]['finish_reason']=='cancelled';r['cancel_preserved']=True;save()
  # Optional modules are not shipped; test selected full target separately.
  api.json('/api/new-chat',{});save_result=settings(profile='quality',context=4096,max_tokens=1536);assert save_result['restart_required'];api.json('/api/restart',{});s,_=wait_state(api,{'ready'},320);assert s['backend']['profile']=='quality' and s['backend']['module'] is None and not s['backend']['approximate'];r['quality_runtime_verified']=True
  q='Write one tiny self-contained HTML5 game. Click a button to gain points; show score, reset button, simple responsive CSS, native JavaScript. No libraries. Return complete HTML from doctype through closing html, code only, under 750 tokens.'
  v=chat(q,1536);v.update(test='quality_full_small_html',html=html(v['text']));r['tests'].append(v);save();print('quality HTML',v['html'],flush=True)
  # GPU mode separate startup; simple genuine numerical question.
  api.json('/api/new-chat',{});settings(profile='gpu',context=4096,max_tokens=64);api.json('/api/restart',{});s,_=wait_state(api,{'ready'},320);assert s['backend']['profile']=='gpu' and s['backend']['module'] is None and s['backend']['arithmetic'].startswith('GPU experts');v=chat('Ответь только числом: сколько будет 3*4?',64);r['tests'].append(dict(v,test='gpu_full_numeric',quality_check='12'in v['text']));save()
 finally:
  stopevent.set();th.join(timeout=3);s=api.json('/api/status')
  if s['state']=='generating':api.json('/api/cancel',{});wait_state(api,{'ready','idle','error'},30)
  api.json('/api/stop',{});r['after_stop']=api.json('/api/status')['state'];save()
if __name__=='__main__':main()
