"""Length, cancellation and exact-prefix continuation. No model or private history."""
import asyncio,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import volt as S
import volt_config as C

class Response:
 def __init__(self,result):self.result=result;self.status=200
 async def __aenter__(self):return self
 async def __aexit__(self,*a):pass
 async def json(self):return self.result

class Session:
 def __init__(self,n,template_exact=True):self.n=n;self.exact=template_exact;self.calls=[]
 async def __aenter__(self):return self
 async def __aexit__(self,*a):pass
 def post(self,url,json,headers):
  self.calls.append((url,json))
  if url.endswith('/apply-template'):
   return Response({'prompt':'PREFIX:'+json['messages'][-1]['content'] if self.exact else 'wrong'})
  return Response({'tokens':list(range(self.n))})

class LengthTests(unittest.IsolatedAsyncioTestCase):
 async def asyncSetUp(self):
  self.temp=tempfile.TemporaryDirectory();self.m=S.Manager(Path(self.temp.name),{k:False for k in C.PROBE_FLAGS});self.m.proc=SimpleNamespace(returncode=None,pid=999);self.m.effective=dict(self.m.settings);self.m.state='ready';self.m.url='http://127.0.0.1:12345';self.m.token='dummy'
 async def asyncTearDown(self):self.temp.cleanup()
 async def begin(self,n,*args,**kw):
  self.session=Session(n)
  with patch.object(S,'ClientSession',return_value=self.session):return await self.m.begin(*args,**kw)
 async def sample(self):
  g=await self.begin(40,[{'role':'user','content':'A test'}],store=True)
  g.assistant='ABC<';g.finish='length';await self.m.finish(g);return g
 async def test_store_length_and_notify(self):
  g=await self.sample();self.assertEqual(len(self.m.history),2);self.assertEqual(self.m.history[-1]['finish_reason'],'length');self.assertIn('лимит',self.m.message.lower());self.assertEqual(self.m.history[-1]['output_limit'],2048)
 async def test_continue_exact_native_prefix_and_no_duplicate(self):
  g=await self.sample();g2=await self.begin(100,None,store=True,continuation_turn_id=g.ident)
  self.assertEqual(g2.payload['messages'][-1]['content'],'ABC<');self.assertEqual(g2.payload['continue_final_message'],'content');self.assertFalse(g2.payload['add_generation_prompt']);self.assertEqual(self.session.calls[0][1]['continue_final_message'],'content')
  g2.assistant='/body>';g2.finish='stop';await self.m.finish(g2);self.assertEqual(len(self.m.history),2);self.assertEqual(self.m.history[-1]['content'],'ABC</body>');self.assertEqual(self.m.history[-1]['finish_reason'],'stop');self.assertEqual(self.m.history[-1]['continued_count'],1)
  with self.assertRaises(S.Conflict):await self.m.begin(None,store=True,continuation_turn_id=g.ident)
 async def test_cancellation_resumes_only_explicitly(self):
  g=await self.begin(40,[{'role':'user','content':'test'}],store=True);g.assistant='FIRST';g.cancelled=True;await self.m.finish(g,True);self.m.state='ready';self.assertEqual(self.m.history[-1]['finish_reason'],'cancelled');self.assertTrue(all(x['cancelled'] for x in self.m.history))
  g2=await self.begin(60,None,store=True,continuation_turn_id=g.ident);g2.assistant='SECOND';g2.finish='stop';await self.m.finish(g2);self.assertEqual(self.m.history[-1]['content'],'FIRSTSECOND');self.assertTrue(all(not x.get('cancelled') for x in self.m.history))
 async def test_mismatch_refused_without_history_change(self):
  g=await self.sample();h=[dict(x) for x in self.m.history]
  with patch.object(S,'ClientSession',return_value=Session(100,False)):
   with self.assertRaises(S.LaunchError):await self.m.begin(None,store=True,continuation_turn_id=g.ident)
  self.assertEqual(h,self.m.history);self.assertEqual(self.m.state,'ready')
 async def test_ui_context_cap_explicit_and_api_unchanged(self):
  g=await self.begin(3700,[{'role':'user','content':'test'}],store=True);self.assertEqual(g.payload['max_tokens'],364);self.assertEqual(g.output_requested,2048);self.assertTrue(g.output_limited_by_context);g.assistant='PART';g.finish='length';await self.m.finish(g);self.assertIn('контекста',self.m.message);self.assertEqual(self.m.history[-1]['limit_kind'],'context')
  with self.assertRaises(C.InvalidSettings):await self.begin(3700,[{'role':'user','content':'test'}],store=False)
  with self.assertRaises(C.InvalidSettings):await self.begin(4060,[{'role':'user','content':'test'}],store=True)
 async def test_timeout_preserves_partial(self):
  g=await self.begin(40,[{'role':'user','content':'test'}],store=True);g.assistant='PART';g.finish='timeout';g.cancelled=True;await self.m.finish(g,True);self.assertEqual(self.m.history[-1]['finish_reason'],'timeout');self.assertEqual(self.m.history[-1]['content'],'PART')

if __name__=='__main__':unittest.main(verbosity=2)
