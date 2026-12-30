#!/usr/bin/env python3
"""Volt: local control plane and streaming runtime for a pinned Gemma backend."""
from __future__ import annotations
import argparse,asyncio,contextlib,fcntl,json,math,os,re,secrets,signal,socket,stat,subprocess,time
from dataclasses import dataclass,field
from pathlib import Path
from typing import Any
from aiohttp import web,ClientSession,ClientTimeout,ClientConnectionError
import volt_config as cfg

ROOT=cfg.ROOT
WEB=ROOT/'web'
CPU_START=72
CPU_STOP=89
RAM_START=16_000_000_000
RAM_STOP=19_800_000_000
RSS_STOP=17_000_000_000
VRAM_START=3200
VRAM_STOP=64

class Conflict(RuntimeError):pass
class LaunchError(RuntimeError):pass

def atomic_json(path:Path,obj):
    tmp=path.with_name(path.name+'.tmp-'+secrets.token_hex(4))
    try:
        fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        try:tmp.unlink()
        except FileNotFoundError:pass

def read_json(path:Path,default):
    if not path.exists():return default
    if path.is_symlink():raise RuntimeError('Symmlinked studio data is not allowed')
    return json.loads(path.read_text(encoding='utf-8'))

def mem_stats():
    vals={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k,v=line.split(':',1)
        if k in ('MemTotal','MemAvailable'):vals[k]=int(v.split()[0])*1024
    total=vals['MemTotal'];available=vals['MemAvailable']
    if not 0<total or not 0<=available<=total:raise OSError('RAM telemetry unavailable')
    return total-available,total

def cpu_c():
    paths=[p.with_name(p.name[:-5]+'input') for p in Path('/sys/class/hwmon').glob('hwmon*/temp*_label') if p.read_text().strip()=='Package id 0']
    if len(paths)!=1:raise OSError('Датчик Intel CPU Package id 0 недоступен.')
    value=int(paths[0].read_text())/1000
    if not math.isfinite(value) or not 0<=value<=150:raise OSError('Датчик CPU вернул недостоверную температуру.')
    return value

def rss_bytes(pid):
    return int(Path(f'/proc/{pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')

def gpu_stats():
    p=subprocess.run(['nvidia-smi','--query-gpu=index,name,temperature.gpu,memory.used,memory.total,memory.free','--format=csv,noheader,nounits'],
        check=True,capture_output=True,text=True,timeout=2)
    rows=[r.strip() for r in p.stdout.splitlines() if r.strip()]
    if len(rows)!=1:raise OSError('Ожидалась единственная локальная NVIDIA GPU')
    idx,name,temp,used,total,free=[x.strip() for x in rows[0].split(',')]
    if idx!='0' or '2050' not in name:raise OSError('Неожиданный GPU: '+name)
    vals={'gpu_c':float(temp),'vram_used_mib':int(used),'vram_total_mib':int(total),'vram_free_mib':int(free)}
    if (not math.isfinite(vals['gpu_c']) or not 0<=vals['gpu_c']<=150 or vals['vram_total_mib']<=0
            or not 0<=vals['vram_free_mib']<=vals['vram_total_mib']
            or not 0<=vals['vram_used_mib']<=vals['vram_total_mib']):raise OSError('GPU telemetry unavailable')
    return vals

def other_servers(own_pid=None):
    out=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name)==own_pid:continue
        try:
            if (p/'comm').read_text().strip()=='llama-server':out.append(int(p.name))
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    return out

def acquire_backend_lock():
    # Separate from each data-directory lock: different HOME/XDG directories
    # must not simultaneously allocate the same physical GPU in Volt.
    p=Path('/tmp')/f'volt-native-{os.getuid()}.lock'
    try:fd=os.open(p,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW|os.O_NONBLOCK,0o600)
    except OSError as e:raise Conflict('Не удалось безопасно зарезервировать локальную GPU.') from e
    try:
        st=os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_mode&0o077 or st.st_nlink!=1:raise Conflict('Небезопасный локальный файл блокировки Volt.')
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise Conflict('Другой экземпляр Volt резервирует GPU. Остановите его модель.')
        return fd
    except BaseException:os.close(fd);raise

def loopback_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        return sock.getsockname()[1]

def now():return time.strftime('%Y-%m-%dT%H:%M:%S%z')

async def terminate_own(proc):
    if proc is None or proc.returncode is not None:return
    try:os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:await asyncio.wait_for(proc.wait(),timeout=8)
    except asyncio.TimeoutError:
        if proc.returncode is None:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        await proc.wait()

@dataclass
class Generation:
    ident:str
    proc:Any
    payload:dict
    settings:dict
    url:str
    headers:dict
    history_epoch:int
    finished:bool=False
    session:Any=None
    response:Any=None
    cancelled:bool=False
    done:asyncio.Event=field(default_factory=asyncio.Event)
    assistant:str=''
    reason:str=''
    finish:str|None=None
    usage:dict|None=None
    timing:dict|None=None
    metrics:dict|None=None
    input_estimate:int|None=None
    stored_user:bool=False
    continuation_turn_id:str|None=None
    continuation_index:int|None=None
    output_requested:int|None=None
    output_limited_by_context:bool=False
    save_error:bool=False

RESUMABLE=frozenset(('length','cancelled','timeout','error'))
def generation_finish(g,error=False):
    if g.finish in ('timeout','error','cancelled'):return g.finish
    if g.cancelled:return 'cancelled'
    if error:return 'error'
    return g.finish or 'error'
def basic_finish_message(g,reason):
    if reason=='length':
        if g.output_limited_by_context:return 'Достигнут доступный предел контекста. Ответ может быть неполным.'
        return f'Достигнут лимит ответа ({g.payload.get("max_tokens", "—")} токенов). Ответ может быть неполным.'
    if reason=='timeout':return 'Нет новых данных от модели в пределах тайм-аута. Частичный ответ сохранён.'
    if reason=='cancelled':return 'Запрос отменён. Частичный ответ сохранён.'
    if reason=='error':return 'Запрос не завершён. Частичный ответ сохранён.'
    return 'Ответ завершён.'
def finish_message(g,reason):
    return basic_finish_message(g,reason)+(' Внимание: не удалось записать историю на диск.' if g.save_error else '')

class Manager:
    def __init__(self,data:Path,features:dict):
        self.data=data;self.features=features;data.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.settings_path=data/'settings.json';self.history_path=data/'history.json'
        try:self.settings=cfg.validate(read_json(self.settings_path,cfg.DEFAULT),features)
        except (ValueError,OSError,TypeError):
            # Preserve a corrupted user file rather than silently overwrite it.
            self.settings=dict(cfg.DEFAULT)
            if self.settings_path.exists():os.replace(self.settings_path,self.settings_path.with_name('settings-invalid-'+str(time.time_ns())+'.json'))
        if not self.settings_path.exists():atomic_json(self.settings_path,self.settings)
        try:
            raw=read_json(self.history_path,[])
            if not isinstance(raw,list) or any(not isinstance(m,dict) or m.get('role') not in ('user','assistant') or not isinstance(m.get('content'),str) for m in raw):raise ValueError('bad history')
            self.history=raw
        except (ValueError,TypeError,OSError):
            self.history=[]
            if self.history_path.exists():os.replace(self.history_path,self.history_path.with_name('history-invalid-'+str(time.time_ns())+'.json'))
        self.lock=asyncio.Lock();self.history_epoch=0
        self.state='idle';self.message='Модель ещё не запущена.'
        self.proc=None;self.job=None;self.gen=None;self.effective=None;self.backend=None
        self.url=None;self.token=None;self.log=None;self.log_pos=0;self.log_partial=''
        self.metrics=None;self.progress=None;self.telemetry={k:None for k in ('cpu_c','gpu_c','ram_used_gb','ram_total_gb','process_rss_gb','vram_used_mib','vram_total_mib','vram_free_mib')}
        self.last_gpu=0.0;self.last_other=0.0;self.gpu_low=0;self.monitor_task=None
        self.stop_requested=False;self.backend_lock=None
    def release_backend_lock(self):
        if self.backend_lock is not None:os.close(self.backend_lock);self.backend_lock=None
    def headers(self):return {'Authorization':'Bearer '+self.token} if self.token else {}
    def pending(self):
        return bool(self.proc and self.effective and cfg.runtime_key(self.settings)!=cfg.runtime_key(self.effective))
    def settings_response(self):
        return {'settings':dict(self.settings),'effective':dict(self.effective) if self.effective else None,
                'running':bool(self.proc and self.proc.returncode is None),'restart_required':self.pending()}
    def status(self):
        return {'state':self.state,'message':self.message,'backend':dict(self.backend) if self.backend else None,'telemetry':dict(self.telemetry),
                'metrics':dict(self.metrics) if self.metrics else None,'progress':dict(self.progress) if self.progress else None,'pending_restart':self.pending()}
    def response(self):return {'ok':True,'state':self.state,'message':self.message}
    async def change(self,raw):
        s=cfg.validate(raw,self.features)
        async with self.lock:
            atomic_json(self.settings_path,s);self.settings=s
            return self.settings_response()
    async def save_history(self):
        if len(self.history)>2000:raise Conflict('История заполнена. Начните новый чат; старый сохранится.')
        atomic_json(self.history_path,self.history)
    async def new_chat(self):
        async with self.lock:
            if self.gen:raise Conflict('Сначала завершите или отмените запрос.')
            if self.history:
                folder=self.data/'chats';folder.mkdir(exist_ok=True,mode=0o700)
                atomic_json(folder/('chat-'+time.strftime('%Y%m%d-%H%M%S')+'-'+secrets.token_hex(3)+'.json'),self.history)
            self.history_epoch+=1;self.history=[];await self.save_history()
            return {'messages':[],'ok':True}
    async def start(self):
        async with self.lock:
            if self.state=='stopping':raise Conflict('Модель ещё останавливается.')
            if self.proc or (self.job and not self.job.done()):raise Conflict('Модель уже запущена или запускается.')
            if other_servers():raise Conflict('Уже работает другой llama-server. Не останавливаю его; освободите ресурс явно.')
            if self.backend_lock is not None:raise Conflict('Ресурс предыдущей модели ещё освобождается.')
            self.backend_lock=acquire_backend_lock()
            self.stop_requested=False;self.metrics=None;self.progress=None
            self.state='cooling';self.message='Проверяю локальные веса, затем 17 секунд безопасной температуры.'
            self.job=asyncio.create_task(self._launch(dict(self.settings)))
            return self.response()
    async def _launch(self,s):
        proc=None
        try:
            port=loopback_port();secret=secrets.token_urlsafe(24)
            args,env,info=await asyncio.to_thread(cfg.build_backend,s,self.features,port,secret)
            # Hash verification is done BEFORE the 17-second sustained check.
            deadline=time.monotonic()+180;consecutive=0
            while consecutive<17:
                if self.stop_requested:return
                if other_servers():raise LaunchError('Другой llama-server запущен; не конкурирую с ним.')
                used,_=mem_stats();temp=cpu_c()
                consecutive=consecutive+1 if temp<=CPU_START and used<RAM_START else 0
                self.state='cooling';self.message=f'Температура {temp:.0f}°C · безопасных секунд {consecutive}/17.'
                if time.monotonic()>deadline:raise LaunchError('Не хватило охлаждения/памяти для безопасного старта.')
                if consecutive<17:await asyncio.sleep(1)
            gpu=await asyncio.to_thread(gpu_stats)
            if gpu['vram_free_mib']<VRAM_START:raise LaunchError('Недостаточно свободной видеопамяти перед запуском.')
            if cpu_c()>CPU_START or mem_stats()[0]>=RAM_START:
                raise LaunchError('Температура/память изменились после проверки. Запустите ещё раз после охлаждения.')
            async with self.lock:
                if self.stop_requested or self.state!='cooling':return
                if other_servers():raise LaunchError('Другой сервер начал работу; не запускаю конкурирующую модель.')
                self.state='loading';self.message='Загружаю проверенную локальную модель.'
                logdir=self.data/'logs';logdir.mkdir(exist_ok=True,mode=0o700)
                path=logdir/('backend-'+time.strftime('%Y%m%d-%H%M%S')+'-'+secrets.token_hex(3)+'.log')
                with path.open('xb') as f:
                    proc=await asyncio.create_subprocess_exec(*args,cwd=cfg.RUNTIME.backend_dir,env=env,stdout=f,stderr=asyncio.subprocess.STDOUT,start_new_session=True)
                self.proc=proc;self.url=f'http://127.0.0.1:{port}';self.token=secret;self.log=path
                self.backend=info;self.log_pos=0;self.log_partial='';self.gpu_low=0
            until=time.monotonic()+180
            async with ClientSession(timeout=ClientTimeout(total=4,connect=2),trust_env=False) as sess:
                while time.monotonic()<until:
                    if self.stop_requested or self.proc is not proc:return
                    if proc.returncode is not None:raise LaunchError('Backend завершился при загрузке. См. собственный журнал.')
                    try:
                        async with sess.get(self.url+'/health',headers=self.headers()) as r:
                            if r.status==200 and (await r.json()).get('status')=='ok':break
                    except (OSError,asyncio.TimeoutError,ClientConnectionError,ValueError):pass
                    await asyncio.sleep(.2)
                else:raise LaunchError('Backend не подтвердил готовность за 180 секунд.')
            raw=path.read_text(errors='replace')
            actual=list(map(int,re.findall(r'n_ctx_seq\s*=\s*(\d+)',raw)))
            if not actual or min(actual)!=s['context']:raise LaunchError(f'Backend выделил неожиданный контекст {actual}, запрошено {s["context"]}.')
            kvs=re.findall(r'CUDA0 KV buffer size\s*=\s*([\d.]+) MiB',raw)
            cache=re.findall(r'MoE cache size\s*=\s*([\d.]+) MiB',raw)
            async with self.lock:
                if self.proc is not proc or self.stop_requested:return
                self.backend={**info,'allocated_context':min(actual),'kv_mib':[float(x) for x in kvs[:2]],'moe_cache_actual_mib':float(cache[0]) if cache else None,'pid':proc.pid}
                self.effective=s;self.state='ready';self.message='Модель готова. Настройки применены к реальному backend.'
        except asyncio.CancelledError:
            if proc:await terminate_own(proc)
            raise
        except Exception as exc:
            if proc:await terminate_own(proc)
            async with self.lock:
                if self.proc is proc or self.proc is None:
                    self.proc=None;self.url=None;self.token=None;self.effective=None
                    self.state='error';self.message=str(exc)[:400]
        finally:
            if self.job is asyncio.current_task():self.job=None
            if self.proc is None:self.release_backend_lock()
    async def stop(self,reason='Модель остановлена.',error=False):
        async with self.lock:
            if self.state=='stopping':return self.response()
            self.stop_requested=True;self.state='stopping';self.message='Останавливаю только собственную модель.'
            job=self.job;proc=self.proc;g=self.gen
            if g:
                g.cancelled=True
                if g.response:g.response.close()
            if job and job is not asyncio.current_task() and not job.done():job.cancel()
        if g and g.session and not g.session.closed:await g.session.close()
        if job and job is not asyncio.current_task() and not job.done():await asyncio.gather(job,return_exceptions=True)
        if proc:await terminate_own(proc)
        if g:await self.finish(g,error=True)
        async with self.lock:
            self.proc=None;self.job=None;self.effective=None;self.url=None;self.token=None;self.gen=None;self.backend=None;self.progress=None
            self.state='error' if error else 'idle';self.message=reason;self.release_backend_lock()
        return self.response()
    async def restart(self):
        await self.stop('Модель остановлена для изменения настроек.')
        return await self.start()
    async def slot_idle(self,g):
        if self.proc is not g.proc or not self.url:return False
        for _ in range(20):
            if self.proc is not g.proc:return False
            try:
                async with ClientSession(timeout=ClientTimeout(total=2),trust_env=False) as s:
                    async with s.get(g.url+'/slots',headers=g.headers) as r:
                        if r.status==200:
                            slots=await r.json()
                            if isinstance(slots,list) and slots and all(x.get('is_processing') is False for x in slots):return True
            except (OSError,asyncio.TimeoutError,ValueError,ClientConnectionError):pass
            await asyncio.sleep(.2)
        return False
    async def cancel(self):
        async with self.lock:
            g=self.gen
            if not g:return self.response()
            g.cancelled=True;self.message='Отменяю запрос и проверяю освобождение backend slot.'
            if g.response:g.response.close()
        if g.session and not g.session.closed:await g.session.close()
        try:await asyncio.wait_for(g.done.wait(),timeout=5)
        except asyncio.TimeoutError:
            if self.proc is g.proc:return await self.stop('Отмена не завершилась вовремя; безопасно остановил собственный backend.')
            return self.response()
        if await self.slot_idle(g):
            async with self.lock:
                if self.proc is g.proc and (self.gen is None or self.gen is g):
                    self.gen=None;self.state='ready';self.progress=None;self.message='Запрос отменён; backend подтвердил свободный slot.'
            return self.response()
        if self.proc is g.proc:return await self.stop('Запрос отменён. Backend не подтвердил свободный slot; остановлен безопасно. Запустите модель снова.')
        return self.response()
    def read_progress(self):
        if not self.log or self.state!='generating' or (self.gen and (self.gen.assistant or self.gen.reason)):return
        try:
            with self.log.open('rb') as f:
                f.seek(self.log_pos);b=f.read(65536);self.log_pos=f.tell()
            if not b:return
            txt=self.log_partial+b.decode(errors='replace');lines=txt.split('\n');self.log_partial=lines.pop()
            for line in lines:
                m=re.search(r'task\.n_tokens\s*=\s*(\d+)',line)
                if m:self.progress={'tokens':0,'total':int(m.group(1))}
                m=re.search(r'prompt processing, n_tokens\s*=\s*(\d+)',line)
                if m and self.progress:self.progress['tokens']=int(m.group(1))
        except OSError:pass
    async def monitor(self):
        while True:
            try:
                proc=self.proc;active=bool(proc and proc.returncode is None)
                used,total=mem_stats();temp=cpu_c();rss=rss_bytes(proc.pid) if active else 0
                self.telemetry.update(cpu_c=temp,ram_used_gb=used/1e9,ram_total_gb=total/1e9,process_rss_gb=rss/1e9)
                if time.monotonic()-self.last_gpu>=.8:
                    gg=await asyncio.to_thread(gpu_stats);self.telemetry.update(gg);self.last_gpu=time.monotonic()
                    self.gpu_low=self.gpu_low+1 if active and gg['vram_free_mib']<VRAM_STOP else 0
                if active and self.proc is proc:
                    reason=None
                    if temp>=CPU_STOP:reason=f'Тепловая защита: CPU {temp:.0f}°C.'
                    elif used>=RAM_STOP:reason='Защита: системная RAM достигла 19.8 ГБ.'
                    elif rss>=RSS_STOP:reason='Защита: RSS модели достигла 17 ГБ.'
                    elif self.gpu_low>=2:reason='Защита: свободная VRAM ниже 64 MiB два замера.'
                    elif time.monotonic()-self.last_other>=1.0:
                        self.last_other=time.monotonic()
                        if other_servers(proc.pid):reason='Появился другой llama-server. Останавливаю только нашу модель.'
                    if reason:await self.stop(reason,error=True)
                    else:self.read_progress()
                elif proc and self.proc is proc and self.state not in ('stopping','idle','error'):
                    await self.stop('Backend неожиданно завершился.',error=True)
            except asyncio.CancelledError:raise
            except (OSError,ValueError,subprocess.SubprocessError,KeyError,IndexError) as exc:
                if self.proc and self.proc.returncode is None:await self.stop('Защита: недоступна телеметрия CPU/RAM/GPU. '+str(exc)[:100],error=True)
                else:
                    self.telemetry['gpu_c']=None;self.telemetry['vram_free_mib']=None
            await asyncio.sleep(.10 if self.proc else .5)
    async def begin(self,messages,*,store=False,overrides=None,max_tokens=None,continuation_turn_id=None,new_message=None):
        async with self.lock:
            if self.state!='ready' or self.proc is None or self.proc.returncode is not None:raise Conflict('Сначала дождитесь готовности модели.')
            if self.gen:raise Conflict('Другой запрос уже выполняется.')
            if self.pending():raise Conflict('Настройки движка изменились. Примените их перезапуском.')
            settings=dict(self.settings)
            if overrides:settings=cfg.validate({**settings,**overrides},self.features)
            target_index=None
            if new_message is not None:
                if not store or continuation_turn_id is not None:raise Conflict('Неверный тип запроса.')
                messages=[{'role':x['role'],'content':x['content']} for x in self.history if not x.get('cancelled')]+[{'role':'user','content':new_message}]
            if continuation_turn_id is not None:
                if settings['thinking']:raise Conflict('Продолжение частичного ответа доступно при выключенных рассуждениях.')
                if (not store or len(self.history)<2 or self.history[-2].get('role')!='user'
                        or self.history[-1].get('role')!='assistant'
                        or any(x.get('turn_id')!=continuation_turn_id for x in self.history[-2:])
                        or self.history[-1].get('finish_reason') not in RESUMABLE
                        or not self.history[-1].get('content')):
                    raise Conflict('Можно продолжить только последний сохранённый незавершённый ответ.')
                # Preserve actual assistant prefix; cancelled pair is restored only
                # by this explicit user action, not silently on a new question.
                messages=[{'role':x['role'],'content':x['content']} for x in self.history[:-2] if not x.get('cancelled')]+[
                    {'role':x['role'],'content':x['content']} for x in self.history[-2:]]
                target_index=len(self.history)-1
            payload=cfg.build_request(messages,settings,max_tokens=max_tokens,continuation=target_index is not None)
            g=Generation(secrets.token_hex(8),self.proc,payload,settings,self.url,self.headers(),self.history_epoch,
                continuation_turn_id=continuation_turn_id,continuation_index=target_index,output_requested=payload['max_tokens'])
            self.gen=g;self.state='generating';self.message='Проверяю размер входа и запас для ответа.'
            self.metrics=None;self.progress=None
            try:self.log_pos=self.log.stat().st_size if self.log else 0
            except OSError:self.log_pos=0
            self.log_partial=''
        try:
            url=g.url;headers=g.headers
            async with ClientSession(timeout=ClientTimeout(total=45,connect=3),trust_env=False) as s:
                template={'messages':payload['messages'],'chat_template_kwargs':payload.get('chat_template_kwargs',{}),'add_generation_prompt':target_index is None}
                if target_index is not None:template['continue_final_message']='content'
                async with s.post(url+'/apply-template',json=template,headers=headers) as r:
                    if r.status!=200:raise LaunchError('Backend не подтвердил шаблон сообщения.')
                    prompt=(await r.json()).get('prompt')
                if not isinstance(prompt,str):raise LaunchError('Backend не вернул текст шаблона.')
                # Never call this continuation if native template did not actually
                # end in the exact stored partial assistant text.
                if target_index is not None and not prompt.endswith(messages[-1]['content']):
                    raise LaunchError('Нативный шаблон не сохранил точное окончание ответа. Продолжение не запущено.')
                async with s.post(url+'/tokenize',json={'content':prompt,'add_special':False},headers=headers) as r:
                    if r.status!=200:raise LaunchError('Backend не смог измерить токены входа.')
                    tokens=(await r.json()).get('tokens')
                if not isinstance(tokens,list):raise LaunchError('Backend не подтвердил количество токенов.')
                n=len(tokens);g.input_estimate=n
                available=settings['context']-n-32
                if payload['max_tokens']>available:
                    if store and available>=16:
                        # UI setting is the ceiling. For full history, use only
                        # remaining verified context and tell user the real limit.
                        payload['max_tokens']=available;g.output_limited_by_context=True
                    else:
                        raise cfg.InvalidSettings(f'Вход {n} токенов + лимит {payload["max_tokens"]} + резерв 32 превышает {settings["context"]}. Свободно {max(0,available)} токенов. Начните новый чат или увеличьте контекст.')
            if g.cancelled:raise Conflict('Запрос отменён до вычисления.')
            self.message=f'Вычисляю вход: около {g.input_estimate} токенов, лимит ответа {payload["max_tokens"]}.'
            if store:
                async with self.lock:
                    if self.gen is not g or g.cancelled:raise Conflict('Запрос отменён.')
                    # User message is committed after validation; no history silently dropped.
                    if target_index is None:
                        if len(self.history)>=1998:raise Conflict('История заполнена. Начните новый чат.')
                        self.history.append({'role':'user','content':messages[-1]['content'],'time':now(),'turn_id':g.ident})
                        g.stored_user=True;await self.save_history()
                    else:
                        if target_index!=len(self.history)-1 or self.history[target_index].get('turn_id')!=continuation_turn_id:
                            raise Conflict('Исходный ответ изменился. Обновите чат.')
                        g.stored_user=True
            return g
        except asyncio.CancelledError:
            await self.finish(g,error=True);raise
        except Exception:
            await self.finish(g,error=True);raise
    async def stream_backend(self,g):
        async with self.lock:
            if g.cancelled or g.finished or self.gen is not g or self.proc is not g.proc:return
        # No total wall-clock stop during healthy generation. The configured
        # timeout applies independently to initial prefill/headers and inactivity.
        idle_timeout=g.settings['timeout']
        timeout=ClientTimeout(total=None,connect=4,sock_read=idle_timeout)
        async with ClientSession(timeout=timeout,trust_env=False) as s:
            async with self.lock:
                if g.cancelled or g.finished or self.gen is not g or self.proc is not g.proc:return
                g.session=s
            if g.cancelled or self.proc is not g.proc:return
            async with s.post(g.url+'/v1/chat/completions',json=g.payload,headers=g.headers) as resp:
                g.response=resp
                if g.cancelled or self.proc is not g.proc:return
                if resp.status!=200:raise LaunchError('Backend отклонил запрос: '+(await resp.text())[:350])
                done=False;deadline=time.monotonic()+idle_timeout
                while True:
                    if g.cancelled:return
                    raw=await asyncio.wait_for(resp.content.readline(),timeout=max(.001,deadline-time.monotonic()))
                    if not raw:break
                    if not raw.startswith(b'data: '):continue
                    val=raw[6:].strip()
                    if val==b'[DONE]':done=True;break
                    event=json.loads(val)
                    if 'error'in event:raise LaunchError('Ошибка backend: '+str(event['error'])[:280])
                    g.timing=event.get('timings') or g.timing;g.usage=event.get('usage') or g.usage
                    for choice in event.get('choices',[]):
                        d=choice.get('delta') or {}
                        if isinstance(d.get('content'),str) and d['content']:
                            g.assistant+=d['content'];deadline=time.monotonic()+idle_timeout
                            if self.gen is g:self.progress=None;self.message='Генерирую ответ…'
                        if isinstance(d.get('reasoning_content'),str) and d['reasoning_content']:
                            if not g.settings['thinking']:raise LaunchError('Backend вернул скрытые рассуждения при отключённом режиме.')
                            g.reason+=d['reasoning_content'];deadline=time.monotonic()+idle_timeout
                            if self.gen is g:self.progress=None;self.message='Генерирую ответ…'
                        g.finish=choice.get('finish_reason') or g.finish
                    if g.finish:deadline=time.monotonic()+idle_timeout
                    yield event
                if g.cancelled:return
                if not done or not g.timing or not g.usage or not g.finish:raise LaunchError('Backend не подтвердил завершение и реальные тайминги.')
                t=g.timing
                def count(key,obj=t):
                    v=obj.get(key)
                    if type(v) not in (int,float) or not math.isfinite(v) or v<0 or int(v)!=v:raise LaunchError('Backend вернул неверный счётчик токенов.')
                    return int(v)
                def millis(key):
                    v=t.get(key)
                    if type(v) not in (int,float) or not math.isfinite(v) or v<0:raise LaunchError('Backend вернул неверные тайминги.')
                    return float(v)
                pn=count('prompt_n');dn=count('predicted_n');pm=millis('prompt_ms');dm=millis('predicted_ms')
                if count('cache_n')!=0:raise LaunchError('Неожиданно использован prompt cache; сравнение невалидно.')
                if pn<=0 or pn+dn>g.settings['context']+1 or dn>g.payload['max_tokens']+1:raise LaunchError('Backend превысил подтверждённый контекст или лимит ответа.')
                for key in ('prompt_tokens','completion_tokens','total_tokens'):
                    if key in g.usage:count(key,g.usage)
                g.metrics={'prompt_n':pn,'predicted_n':dn,'prompt_ms':pm,'predicted_ms':dm,
                    'prompt_per_second':pn*1000/pm if pm>0 else None,
                    'predicted_per_second':max(0,dn-1)*1000/dm if dm>0 and dn>1 else None,
                    'context':g.settings['context'],'cache_n':int(t['cache_n']),'finish':g.finish,
                    'used_context':pn+dn,'draft_n':t.get('draft_n'),'draft_n_accepted':t.get('draft_n_accepted'),
                    'output_limit':g.payload['max_tokens'],'requested_output_limit':g.output_requested,'limit_kind':'context' if g.output_limited_by_context else 'setting',
                    'requested_sampling':{k:g.settings[k] for k in cfg.SAMPLING_KEYS}}
    async def finish(self,g,error=False):
        async with self.lock:
            if g.finished:return
            g.finished=True
            try:
                if g.stored_user and g.history_epoch==self.history_epoch:
                    reason=generation_finish(g,error)
                    if g.continuation_index is not None:
                        i=g.continuation_index
                        if i==len(self.history)-1 and self.history[i].get('turn_id')==g.continuation_turn_id:
                            message=self.history[i]
                            if g.assistant or g.reason or reason not in RESUMABLE:
                                message['content']+=g.assistant
                                if g.reason:message['reasoning']=message.get('reasoning','')+g.reason
                                message['finish_reason']=reason
                                message['continued_count']=message.get('continued_count',0)+1
                                message['output_limit']=g.payload.get('max_tokens')
                                message['limit_kind']='context' if g.output_limited_by_context else 'setting'
                                if reason in ('cancelled','timeout','error'):
                                    message['cancelled']=True;self.history[i-1]['cancelled']=True
                                else:
                                    message.pop('cancelled',None);self.history[i-1].pop('cancelled',None)
                    else:
                        if g.cancelled or error:
                            for item in self.history:
                                if item.get('turn_id')==g.ident:item['cancelled']=True
                        if g.assistant or g.reason:
                            message={'role':'assistant','content':g.assistant,'time':now(),'turn_id':g.ident,'finish_reason':reason,
                                'output_limit':g.payload.get('max_tokens'),'limit_kind':'context' if g.output_limited_by_context else 'setting'}
                            if g.reason:message['reasoning']=g.reason
                            if g.cancelled or error:message['cancelled']=True
                            self.history.append(message)
                    try:await self.save_history()
                    except (OSError,Conflict):g.save_error=True;self.message='Не удалось сохранить историю.'
                if self.gen is g:
                    self.gen=None
                    if g.metrics:self.metrics=g.metrics
                    self.progress=None
                    if self.proc is g.proc and self.state not in ('stopping','error'):
                        if g.cancelled:
                            self.state='generating';self.message='Ожидаю подтверждения свободного slot.'
                        else:self.state='ready';self.message=finish_message(g,generation_finish(g,error))
            finally:g.done.set()
    async def failed_stream(self,g,reason='error'):
        if g.finished:return
        # Unexpected disconnect/timeout needs the same upstream slot proof as
        # explicit cancellation. Do not mark ready while it may still compute.
        g.finish=reason;g.cancelled=True
        if g.response:g.response.close()
        if g.session and not g.session.closed:await g.session.close()
        await self.finish(g,error=True)
        if await self.slot_idle(g):
            async with self.lock:
                if self.proc is g.proc and not self.gen:
                    self.state='ready';self.progress=None;self.message=finish_message(g,reason)+' Backend свободен.'
        elif self.proc is g.proc:await self.stop('Запрос прерван; безопасно остановил занятый backend. Запустите модель снова.')
    async def shutdown(self):
        if self.monitor_task:self.monitor_task.cancel();await asyncio.gather(self.monitor_task,return_exceptions=True)
        await self.stop()

async def json_body(req):
    if req.content_type!='application/json':raise cfg.InvalidSettings('Требуется Content-Type: application/json')
    try:return await req.json()
    except (ValueError,TypeError):raise cfg.InvalidSettings('Некорректный JSON')
def json_response(data,status=200):return web.json_response(data,status=status,dumps=lambda x:json.dumps(x,ensure_ascii=False))

def make_app(data,port,probe):
    m=Manager(data,cfg.verified_features(probe))
    allowed={f'127.0.0.1:{port}',f'localhost:{port}'}
    @web.middleware
    async def local_security(req,handler):
        if req.host.lower() not in allowed:return json_response({'error':'Разрешён только локальный Host.'},403)
        if req.headers.get('Origin') not in (None,*['http://'+a for a in allowed]):return json_response({'error':'Запрещён внешний Origin.'},403)
        if req.headers.get('Sec-Fetch-Site')=='cross-site':return json_response({'error':'Запрещён межсайтовый запрос.'},403)
        try:r=await handler(req)
        except cfg.InvalidSettings as exc:r=json_response({'error':str(exc)},400)
        except Conflict as exc:r=json_response({'error':str(exc)},409)
        except LaunchError as exc:r=json_response({'error':str(exc)},502)
        except web.HTTPException as exc:r=json_response({'error':exc.reason},exc.status)
        if not r.prepared:
            r.headers['X-Content-Type-Options']='nosniff'
            r.headers['Referrer-Policy']='no-referrer'
            r.headers['Cache-Control']='no-store'
            r.headers['Content-Security-Policy']="default-src 'self'; connect-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; script-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        return r
    app=web.Application(client_max_size=1024*1024,middlewares=[local_security]);app['manager']=m
    async def start_monitor(app):m.monitor_task=asyncio.create_task(m.monitor())
    async def cleanup(app):await m.shutdown()
    app.on_startup.append(start_monitor);app.on_cleanup.append(cleanup)
    async def index(req):return web.FileResponse(WEB/'index.html')
    async def static(req):
        name=req.match_info['name']
        if name not in ('app.js','style.css','styles.css','favicon.svg','index.html'):raise web.HTTPNotFound()
        p=WEB/name
        if not p.is_file() or p.is_symlink():raise web.HTTPNotFound()
        return web.FileResponse(p)
    async def cap(req):return json_response(cfg.capabilities(m.features))
    async def settings(req):return json_response(m.settings_response() if req.method=='GET' else await m.change(await json_body(req)))
    async def status(req):return json_response(m.status())
    async def action(req):
        body=await json_body(req)
        if body!={}:raise cfg.InvalidSettings('Для действия нужен пустой JSON-объект.')
        return json_response(await {'start':m.start,'stop':m.stop,'restart':m.restart,'cancel':m.cancel,'new-chat':m.new_chat}[req.match_info['action']]())
    async def history(req):return json_response({'messages':m.history})
    async def sse_write(resp,obj):
        await resp.write(('data: '+json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n\n').encode())
    async def chat(req):
        body=await json_body(req)
        text=body.get('message') if isinstance(body,dict) and set(body)=={'message'} else None
        if not isinstance(text,str) or not text.strip():raise cfg.InvalidSettings('Введите текст сообщения.')
        g=await m.begin(None,store=True,new_message=text)
        return await chat_stream(req,g)
    async def continue_chat(req):
        body=await json_body(req)
        ident=body.get('turn_id') if isinstance(body,dict) and set(body)=={'turn_id'} else None
        if not isinstance(ident,str) or not re.fullmatch(r'[0-9a-f]{16}',ident):raise cfg.InvalidSettings('Укажите сохранённый незавершённый ответ.')
        g=await m.begin(None,store=True,continuation_turn_id=ident)
        return await chat_stream(req,g)
    async def chat_stream(req,g):
        turn_id=g.continuation_turn_id or g.ident
        resp=web.StreamResponse(headers={'Content-Type':'text/event-stream; charset=utf-8','Cache-Control':'no-store','X-Accel-Buffering':'no'})
        try:
            await resp.prepare(req)
            await sse_write(resp,{'type':'status','message':m.message,'turn_id':turn_id,'output_limit':g.payload['max_tokens'],
                'requested_output_limit':g.output_requested,'limit_kind':'context' if g.output_limited_by_context else 'setting'})
            async for e in m.stream_backend(g):
                for c in e.get('choices',[]):
                    d=c.get('delta') or {}
                    if d.get('content'):await sse_write(resp,{'type':'delta','content':d['content']})
                    if d.get('reasoning_content'):await sse_write(resp,{'type':'reasoning','content':d['reasoning_content']})
            if g.cancelled:
                await m.finish(g,error=True)
                reason=generation_finish(g,True)
                await sse_write(resp,{'type':'done','message':finish_message(g,reason),'finish_reason':reason,'turn_id':turn_id})
            else:
                await m.finish(g)
                await sse_write(resp,{'type':'metrics','metrics':g.metrics})
                reason=generation_finish(g)
                await sse_write(resp,{'type':'done','message':finish_message(g,reason),'finish_reason':reason,'turn_id':turn_id,'output_limit':g.payload['max_tokens'],
                    'limit_kind':'context' if g.output_limited_by_context else 'setting'})
        except (ConnectionResetError,asyncio.CancelledError):
            await m.failed_stream(g)
        except Exception as exc:
            reason='cancelled' if g.cancelled else 'timeout' if isinstance(exc,asyncio.TimeoutError) else 'error'
            if g.cancelled:await m.finish(g,error=True)
            else:await m.failed_stream(g,reason)
            try:await sse_write(resp,{'type':'error','error':finish_message(g,reason) if reason!='error' else str(exc)[:400],
                'finish_reason':reason,'turn_id':turn_id})
            except ConnectionResetError:pass
        finally:
            with contextlib.suppress(ConnectionResetError):await resp.write_eof()
        return resp
    async def models(req):return json_response({'object':'list','data':[{'id':'gemma','object':'model','owned_by':'local'}]})
    async def openai_chat(req):
        b=await json_body(req)
        if not isinstance(b,dict):raise cfg.InvalidSettings('Ожидается объект запроса.')
        if b.get('model','gemma')!='gemma':raise cfg.InvalidSettings('Разрешена только локальная модель gemma.')
        allowed={'model','messages','stream','max_tokens','stream_options',*cfg.SAMPLING_KEYS}
        if set(b)-allowed:raise cfg.InvalidSettings('Неподдерживаемые параметры: '+', '.join(sorted(set(b)-allowed)))
        if type(b.get('stream',False)) is not bool:raise cfg.InvalidSettings('stream: true или false')
        overrides={k:b[k] for k in cfg.SAMPLING_KEYS if k in b}
        g=await m.begin(b.get('messages'),overrides=overrides,max_tokens=b.get('max_tokens'))
        streaming=b.get('stream',False)
        resp=None
        if streaming:resp=web.StreamResponse(headers={'Content-Type':'text/event-stream; charset=utf-8','Cache-Control':'no-store'})
        try:
            if resp is not None:await resp.prepare(req)
            async for event in m.stream_backend(g):
                if resp is not None:
                    e=dict(event);e['model']='gemma';await sse_write(resp,e)
            if g.cancelled:
                await m.finish(g,error=True)
                if resp is not None:await sse_write(resp,{'error':{'message':'Cancelled'}})
                else:return json_response({'error':'Cancelled'},409)
            else:await m.finish(g)
            if resp is not None:
                await resp.write(b'data: [DONE]\n\n');await resp.write_eof();return resp
            msg={'role':'assistant','content':g.assistant}
            if g.reason:msg['reasoning_content']=g.reason
            return json_response({'id':'chatcmpl-'+g.ident,'object':'chat.completion','created':int(time.time()),'model':'gemma','choices':[{'index':0,'message':msg,'finish_reason':g.finish}],'usage':g.usage,'timings':g.timing})
        except (ConnectionResetError,asyncio.CancelledError):
            await m.failed_stream(g)
            return resp if resp is not None else json_response({'error':'Connection closed'},499)
        except Exception as exc:
            if g.cancelled:await m.finish(g,error=True)
            else:await m.failed_stream(g,'timeout' if isinstance(exc,asyncio.TimeoutError) else 'error')
            if resp is not None:
                with contextlib.suppress(ConnectionResetError):await sse_write(resp,{'error':{'message':str(exc)[:400]}});await resp.write_eof()
                return resp
            raise LaunchError(str(exc)[:400])
    app.router.add_get('/',index);app.router.add_get('/api/capabilities',cap);app.router.add_get('/api/settings',settings);app.router.add_post('/api/settings',settings)
    app.router.add_get('/api/status',status);app.router.add_get('/api/history',history);app.router.add_post('/api/chat',chat);app.router.add_post('/api/continue',continue_chat)
    app.router.add_post('/api/{action:start|stop|restart|cancel|new-chat}',action)
    app.router.add_get('/v1/models',models);app.router.add_post('/v1/chat/completions',openai_chat)
    app.router.add_get('/{name}',static)
    return app

def secure_data_dir(path):
    p=Path(path).expanduser().absolute()
    if p.is_symlink():raise cfg.ConfigError('Каталог данных не должен быть символической ссылкой.')
    p.mkdir(parents=True,exist_ok=True,mode=0o700)
    st=p.stat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid!=os.getuid() or st.st_mode&0o077:
        raise cfg.ConfigError('Каталог данных должен принадлежать текущему пользователю, разрешения 0700.')
    # Never choose the source directory, to keep release packages free of chats.
    if p.resolve().is_relative_to(ROOT):raise cfg.ConfigError('Укажите отдельный каталог данных вне дерева исходников Volt.')
    return p.resolve()
def main():
    parser=argparse.ArgumentParser(description='Volt — local inference control plane')
    parser.add_argument('--port',type=int,default=8098)
    parser.add_argument('--config',type=Path,default=cfg.default_config_path(),help='local trusted runtime.json')
    parser.add_argument('--data-dir',type=Path,default=cfg.default_data_dir(),help='private data directory; default XDG')
    parser.add_argument('--check-config',action='store_true',help='validate exact dependencies and hashes, no server or model')
    a=parser.parse_args()
    if not 1024<=a.port<=65535:parser.error('Invalid local port')
    os.umask(0o077)
    try:
        r=cfg.configure_runtime(a.config)
        if a.check_config:
            print(json.dumps(cfg.verify_runtime(r),ensure_ascii=False));return
        data=secure_data_dir(a.data_dir)
        # Only one Volt instance per private data directory. Existing native
        # runtime detection additionally rejects competing backends regardless of HOME.
        fd=os.open(data/'.volt-instance.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
        lock=os.fdopen(fd,'a')
    except (OSError,ValueError,cfg.ConfigError) as e:raise SystemExit('Volt: '+str(e))
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Volt already running with this data directory.')
    try:web.run_app(make_app(data,a.port,False),host='127.0.0.1',port=a.port,print=lambda s:print(s,flush=True),access_log=None)
    finally:lock.close()
if __name__=='__main__':main()
