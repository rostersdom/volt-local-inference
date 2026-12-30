"""Local controls for a verified Gemma engine, not a replacement model graph."""
from __future__ import annotations
import hashlib, json, os, re, stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any
ROOT=Path(__file__).resolve().parent
MODEL_SHA='89016538676acaca1b74f13b0bba3fdb2317c522f883505a098af4c013fc59fb'
MODEL_SIZE=13_917_728_864
ASSISTANT_SHA='0cf1dcc11abcb70f65973c75d9a268b051b9ca6bc55bd2fe868d90d50f31811b'
RUNTIME_HASHES={
 'llama-server':'cee007021d2d6d2fc6a0c97f19d7b4ce5549fd058a767a7cd85c25720d4e283c',
 'libggml-base.so.1':'f1ae52b2a1e32502cb8e813e6888f00ddc2319c94e78121a151044951e30c319',
 'libllama-common.so.1':'cebaa169c806dea3b027bea37fa9a8e2e9b674df490727d79a7908863104bab7',
 'libllama.so.1':'eff1e1389ac4c75b5252ce6478814899c570332b1b6453ad6ee48d159695987c',
 'libllama-server-impl.so':'ea08bf12ff267dcd67bc10b88fb3fbfe5af64e6d478bd4c6bcf7cc072495a06b',
 'libggml-cpu-icelake.so':'ef0c2b7d4ea659321b4208a9a45725e7fd550eeb7e306069c4bb57b14cc2a089',
 'libggml-cuda.so':'f49c4fea370673fa9fb79778b3fddebdd333801b503a2b53a63796213c983705',
 'libggml.so.1':'48d4b3eaa0b3ecee71f5b089ea17aecbcb0b2fbd63fca4236af34ce5c3f9a395',
}
CUDA_HASHES={
 'libcudart.so.13':'be114eaabb3f3251cf30b6e334be5e8c3cf1b12c0a11c17295a810dd83cc141a',
 'libcublas.so.13':'b43f57b2185afdc10537b8422177edc7c1436f98cced0d2dc216b5acf9eeb00c',
 'libcublasLt.so.13':'34e7a85fe998f33cff4e66968eb32b86ae973e10a66fc62e9ddb58d37763a1ff',
}
STABLE_PROMPT='Отвечай сразу и по существу. На простой вопрос дай краткий ответ без рассуждений.'
MODEL_LABEL='Gemma 4 26B-A4B · IQ4_XS (tested local variant)'
class ConfigError(RuntimeError):pass
@dataclass(frozen=True)
class RuntimeSpec:
    backend_dir:Path
    cuda_lib_dir:Path
    model_path:Path
    assistant_path:Path
    native_modules:dict
    @property
    def server(self):return self.backend_dir/'llama-server'
RUNTIME:RuntimeSpec|None=None
_CHECKED={}
def default_config_path():
    return Path(os.environ.get('XDG_CONFIG_HOME') or Path.home()/'.config')/'volt'/'runtime.json'
def default_data_dir():
    return Path(os.environ.get('XDG_DATA_HOME') or Path.home()/'.local/share')/'volt'
def local_path(raw,k,directory=False):
    if not isinstance(raw,str) or not raw or any(x in raw for x in ('\x00','\r','\n',':')) or not Path(raw).is_absolute() or raw.startswith('//'):
        raise ConfigError(f'{k}: нужен абсолютный локальный путь, не URL.')
    try:p=Path(raw).resolve(strict=True)
    except (OSError,ValueError,RuntimeError) as e:raise ConfigError(f'{k}: путь не существует или недоступен.') from e
    if (directory and not p.is_dir()) or (not directory and not p.is_file()):raise ConfigError(f'{k}: неожиданный тип файла.')
    if any(x in str(p) for x in (':','\r','\n')):raise ConfigError(f'{k}: недопустимое имя.')
    return p
def strict_object(items):
    out={}
    for key,value in items:
        if key in out:raise ConfigError('Обнаружен повторный ключ в runtime.json.')
        out[key]=value
    return out

def load_runtime(path):
    p=Path(path).expanduser()
    try:
        fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        with os.fdopen(fd,'rb') as f:
            st=os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_mode&0o022 or st.st_size>65536:
                raise ConfigError('Конфигурация должна быть обычным файлом текущего пользователя, недоступным для изменения другим.')
            raw=json.load(f,object_pairs_hook=strict_object)
    except (OSError,ValueError,TypeError) as e:raise ConfigError('Нет корректного локального runtime.json. См. runtime.example.json и README.') from e
    wanted={'schema_version','backend_dir','cuda_lib_dir','model_path','assistant_path','native_modules'}
    if not isinstance(raw,dict) or set(raw)!=wanted or type(raw.get('schema_version')) is not int or raw['schema_version']!=1:raise ConfigError('Неизвестная схема runtime.json; ожидается schema_version=1.')
    native=raw['native_modules']
    if not isinstance(native,dict) or set(native)-EXPECTED.keys():raise ConfigError('native_modules: допустимы stable, previous, original.')
    r=RuntimeSpec(local_path(raw['backend_dir'],'backend_dir',True),local_path(raw['cuda_lib_dir'],'cuda_lib_dir',True),
        local_path(raw['model_path'],'model_path'),local_path(raw['assistant_path'],'assistant_path'),{k:local_path(v,'native_modules.'+k) for k,v in native.items()})
    if not r.server.is_file() or not os.access(r.server,os.X_OK):raise ConfigError('Проверенный llama-server отсутствует или не исполняемый.')
    return r
def configure_runtime(path):
    global RUNTIME
    RUNTIME=None;DEFAULT['profile']='stable';_CHECKED.clear();r=load_runtime(path);RUNTIME=r
    DEFAULT['profile']='stable' if 'stable' in r.native_modules else 'quality'
    return r
def check_hash(path,expected,label):
    try:
        st=path.stat();key=(str(path),st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns,expected)
        if key in _CHECKED:return
        if digest(path)!=expected:raise ConfigError(f'{label}: SHA-256 не совпадает с проверенной сборкой.')
        after=path.stat()
        if (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)!=(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns):raise ConfigError(f'{label}: файл изменился во время проверки.')
        _CHECKED[key]=True
    except OSError as e:raise ConfigError(f'{label}: файл недоступен.') from e
def verify_runtime(r=None):
    r=r or RUNTIME
    if r is None:raise ConfigError('Сначала настройте runtime.json.')
    if r.model_path.stat().st_size!=MODEL_SIZE:raise ConfigError('Target GGUF: размер не совпадает с проверенной моделью.')
    for path in (r.model_path,r.assistant_path):
        with path.open('rb') as f:
            if f.read(8)!=b'GGUF\x03\x00\x00\x00':raise ConfigError('Ожидается локальный GGUF v3.')
    check_hash(r.model_path,MODEL_SHA,'Target GGUF');check_hash(r.assistant_path,ASSISTANT_SHA,'MTP assistant GGUF')
    for name,value in RUNTIME_HASHES.items():check_hash(r.backend_dir/name,value,name)
    for name,value in CUDA_HASHES.items():
        first=r.backend_dir/name;chosen=first if first.is_file() else r.cuda_lib_dir/name
        check_hash(chosen,value,name)
    for p,mod in r.native_modules.items():check_hash(mod,EXPECTED[p],'Native module '+p)
    return {'verified':True,'target_bytes':MODEL_SIZE,'runtime_components':len(RUNTIME_HASHES),'cuda_components':len(CUDA_HASHES),'module_profiles':sorted(r.native_modules)}
ENGINES={'stable':'gemma-stable','previous':'gemma-stable-previous','original':'gemma-stable-original','quality':'gemma-quality','gpu':'gemma-gpu'}
EXPECTED={
 'stable':'e51259f483affb7699b39174c19447c142f59d2d0ecffd69bc7ce20d46f783da',
 'previous':'3942ca0514122610bc4b25b6126aefbc71ee0827903e72df11b0dd67ea2178a3',
 'original':'45fc19dd6c98767e271ae09a56855951c1b63fbab1b80c51d555a18107f62d18'}
DEFAULT={'profile':'stable','model':'gemma','context':4096,'thinking':False,'reasoning_budget':64,
 'max_tokens':2048,'timeout':600,'temperature':0.0,'top_p':0.95,'top_k':40,'seed':42,'repeat_penalty':1.0,'threads':6,'draft':'mtp'}
RUNTIME_KEYS=('profile','model','context','thinking','reasoning_budget','threads','draft')
SAMPLING_KEYS=('temperature','top_p','top_k','seed','repeat_penalty')
PROBE_FLAGS={'quality_sampling':True,'quality_thinking':True,'quality_threads4':True,'quality_draft_none':True}
def verified_features(probe=False):
    if probe:return dict(PROBE_FLAGS)
    p=ROOT/'verified-features.json'
    if not p.is_file():return {k:False for k in PROBE_FLAGS}
    try:
        x=json.loads(p.read_text())
        return {k:x.get(k) is True for k in PROBE_FLAGS}
    except (OSError,ValueError,TypeError):
        return {k:False for k in PROBE_FLAGS}
def profile_info(features):
    profiles=[
     {'id':'stable','label':'Stable Max','description':'Точный ускоренный CPU-кернел прежнего приблизительного Gemma. Лучший измеренный decode; известны ошибки точного копирования слов. Не полный target.','contexts':[4096,8192,16384],'contextMax':16384,'sampling':False,'thinking':False,'threadOptions':[6],'draftOptions':['mtp'],'approximate':True},
     {'id':'previous','label':'Stable Previous','description':'Предыдущий проверенный tuned: 69.35–69.89 ток/с, тот же приблизительный режим.','contexts':[4096],'contextMax':4096,'sampling':False,'thinking':False,'threadOptions':[6],'draftOptions':['mtp'],'approximate':True},
     {'id':'original','label':'Stable Original','description':'Исходный прежний режим без последних локальных ускорений.','contexts':[4096],'contextMax':4096,'sampling':False,'thinking':False,'threadOptions':[6],'draftOptions':['mtp'],'approximate':True},
     {'id':'quality','label':'Quality / Full target','description':'Полный target для установленных квантизованных весов; без pruned MoE и компактной проекции. Медленнее stable.','contexts':[4096],'contextMax':4096,'sampling':features['quality_sampling'],'thinking':features['quality_thinking'],'threadOptions':[4,6] if features['quality_threads4'] else [6],'draftOptions':['mtp','none'] if features['quality_draft_none'] else ['mtp'],'approximate':False},
     {'id':'gpu','label':'GPU / Full target','description':'Арифметика экспертов на GPU; веса частично в RAM и подгружаются. Полная модель, очень медленно на 4 ГБ.','contexts':[4096],'contextMax':4096,'sampling':False,'thinking':False,'threadOptions':[6],'draftOptions':['mtp'],'approximate':False}]
    return profiles if RUNTIME is None else [p for p in profiles if not p['approximate'] or p['id'] in RUNTIME.native_modules]
def capabilities(features):
    return {'models':[{'id':'gemma','label':MODEL_LABEL,'path':str(RUNTIME.model_path) if RUNTIME else None,
      'assistant':str(RUNTIME.assistant_path) if RUNTIME else None}],
      'profiles':profile_info(features),'contextMax':max(p['contextMax'] for p in profile_info(features)),'contextStep':256,'thinkingBudget':[16,256],
      'memory':{'start_system_gb':16,'stop_system_gb':19.8,'stop_rss_gb':17,'start_cpu_c':72,'start_cpu_seconds':17,'stop_cpu_c':89,'start_vram_mib':3200,'stop_vram_mib':64},
      'local_only':True,'runtime':'Volt — local control API + pinned external llama.cpp/ggml runtime, not an independent model graph'}
def normalized_defaults(profile=None):
    s=dict(DEFAULT);s['profile']=profile or DEFAULT['profile']
    return s
class InvalidSettings(ValueError):pass
def integer(s,k,lo,hi):
    v=s[k]
    if type(v) is not int or not lo<=v<=hi:raise InvalidSettings(f'{k}: целое число от {lo} до {hi}')
    return v
def number(s,k,lo,hi):
    v=s[k]
    if type(v) not in (int,float) or not lo<=v<=hi:raise InvalidSettings(f'{k}: число от {lo} до {hi}')
    return float(v)
def validate(raw: Any,features:dict)->dict:
    if not isinstance(raw,dict):raise InvalidSettings('Настройки должны быть JSON-объектом')
    unknown=set(raw)-DEFAULT.keys()
    if unknown:raise InvalidSettings('Неизвестные настройки: '+', '.join(sorted(unknown)))
    s={**DEFAULT,**raw}
    if not isinstance(s['profile'],str) or s['profile'] not in ENGINES:raise InvalidSettings('Неизвестный профиль')
    if not isinstance(s['model'],str) or s['model']!='gemma':raise InvalidSettings('Разрешена только установленная локальная Gemma 4')
    p=next((x for x in profile_info(features) if x['id']==s['profile']),None)
    if p is None:raise InvalidSettings('Профиль недоступен: соответствующий локальный модуль не настроен.')
    ctx=integer(s,'context',4096,p['contextMax'])
    if ctx%256:raise InvalidSettings('Контекст должен быть кратным 256 токенам')
    if s['profile']!='stable' and ctx!=4096:raise InvalidSettings('Контекст больше 4K проверен только на Stable Max')
    if type(s['thinking']) is not bool:raise InvalidSettings('thinking: true или false')
    integer(s,'reasoning_budget',16,256)
    if s['thinking'] and not p['thinking']:raise InvalidSettings('Рассуждения недоступны на этом профиле')
    integer(s,'max_tokens',16,min(4096,ctx-256))
    integer(s,'timeout',30,1800)
    # Large uncached prefills on tested 16K took ~8 minutes: never auto-expire
    # a valid long request at a short fixed transport timeout.
    if ctx>=8192 and s['timeout']<300:raise InvalidSettings('Для ≥8K нужен таймаут хотя бы 300 секунд')
    if ctx>=12288 and s['timeout']<540:raise InvalidSettings('Для большого контекста нужен таймаут хотя бы 540 секунд')
    s['temperature']=number(s,'temperature',0,2)
    s['top_p']=number(s,'top_p',0.01,1)
    integer(s,'top_k',0,100);integer(s,'seed',-1,2**31-1)
    s['repeat_penalty']=number(s,'repeat_penalty',0.8,1.5)
    if not p['sampling']:
        if any(s[k]!=DEFAULT[k] for k in SAMPLING_KEYS):raise InvalidSettings('Этот профиль использует фиксированный sampler; изменяемый sampler только в Quality')
    if type(s['threads']) is not int or s['threads'] not in p['threadOptions']:raise InvalidSettings('Непроверенное число CPU-потоков для профиля')
    if not isinstance(s['draft'],str) or s['draft'] not in p['draftOptions']:raise InvalidSettings('Непроверенный режим draft для профиля')
    return s
def runtime_key(s):
    return tuple(s[x] if x!='reasoning_budget' or s['thinking'] else DEFAULT[x] for x in RUNTIME_KEYS)
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def setarg(argv,k,v):
    if k in argv:argv[argv.index(k)+1]=str(v)
    else:argv.extend((k,str(v)))
def drop_arg(argv,k):
    while k in argv:
        i=argv.index(k);del argv[i:i+2]
def env_for(overrides):
    # Native runtime receives only basic session locale/path, not inherited
    # API credentials, proxy addresses or override variables.
    e={k:v for k,v in os.environ.items() if k in ('PATH','HOME','LANG','LANGUAGE','TZ','TMPDIR') or k.startswith('LC_')}
    e.update(overrides);e['NO_PROXY']='127.0.0.1,localhost'
    return e

def build_backend(s,features,port,token=None):
    s=validate(s,features);r=RUNTIME
    if r is None:raise ConfigError('Runtime не настроен.')
    verify_runtime(r)
    engine=ENGINES[s['profile']];model=r.model_path;assistant=r.assistant_path
    alias=re.sub(r'[^A-Za-z0-9._-]+','-',model.stem).strip('-')[:120] or 'local-model'
    argv=[str(r.server),'--model',str(model),'--alias',alias,'--host','127.0.0.1','--port',str(port),
        '--no-webui','--device','CUDA0','--fit','on','--fit-target','192','--fit-ctx',str(s['context']),'--ctx-size',str(s['context']),
        '--parallel','1','--threads','6','--threads-batch','6','--batch-size','256','--ubatch-size','64','--cache-ram','0',
        '--jinja','--no-warmup','--fit-ubatch','off','--cpu-moe','--moe-cache-mib','1060','--moe-cache-cpu-share','0' if s['profile']=='gpu' else '1',
        '--model-draft',str(assistant),'--spec-type','draft-mtp','--spec-draft-ngl','all','--spec-draft-device','CUDA0','--spec-draft-n-max','3',
        '--reasoning-budget','0','--no-reasoning-preserve','--cache-prompt','--spec-draft-p-min','0','--temp','0','--top-k','40',
        '--cpu-mask','0x3f','--cpu-strict','1','--reasoning','off','--chat-template-kwargs','{"enable_thinking":false}',
        '--load-mode','mmap','--ctx-checkpoints','0']
    env={'LD_LIBRARY_PATH':f'{r.backend_dir}:{r.cuda_lib_dir}','GGML_VK_VISIBLE_DEVICES':'0','GGML_CUDA_FUSE_GEMMA4_TAIL':'1','GGML_CUDA_FUSE_GEMMA4_TAIL_MULTI':'1','LD_PRELOAD':''}
    if s['profile'] in EXPECTED:
        env.update(LD_PRELOAD=str(r.native_modules[s['profile']]),INKLING_GEMMA_DECODE='stable',INKLING_GEMMA_VOCAB=str(assistant))
        if s['profile'] in ('stable','previous'):env['CUT']='6'
        for t in (98,100,101):argv.extend(('--logit-bias',f'{t}-inf'))
    else:
        argv.extend(('--logit-bias','98-inf,100-inf,101-inf'))
        if s['profile']=='gpu':env['LLAMA_MOE_PROMPT_CPU']='0'
    for k,v in {'--host':'127.0.0.1','--port':port,'--ctx-size':s['context'],'--fit-ctx':s['context'],'--ubatch-size':32 if s['context']>4096 else 64,
                '--threads':s['threads'],'--threads-batch':s['threads'],'--log-verbosity':4,
                '--cache-type-k':'f16','--cache-type-v':'f16','--cache-type-k-draft':'f16','--cache-type-v-draft':'f16'}.items():setarg(argv,k,v)
    if s['threads']!=6:
        setarg(argv,'--cpu-mask',hex((1<<s['threads'])-1))
    if '--no-context-shift' not in argv:argv.append('--no-context-shift')
    if '--no-webui' not in argv:argv.append('--no-webui')
    if s['draft']=='none':
        for k in ('--model-draft','--spec-draft-ngl','--spec-draft-device','--spec-draft-n-max','--spec-draft-p-min','--cache-type-k-draft','--cache-type-v-draft'):drop_arg(argv,k)
        setarg(argv,'--spec-type','none')
    if s['thinking']:
        drop_arg(argv,'--logit-bias')
        setarg(argv,'--reasoning','on');setarg(argv,'--chat-template-kwargs','{"enable_thinking":true}')
        # The request carries the same real budget, rather than a UI-only value.
        for k in ('--reasoning-budget',):drop_arg(argv,k)
        setarg(argv,'--reasoning-budget',s['reasoning_budget'])
    if token: setarg(argv,'--api-key',token)
    # A local API key is used only between our controller and its own backend.
    # It is never returned to the browser or written to settings.
    info={'name':'Pinned llama.cpp/ggml CUDA + optional local native module' if s['profile'] in EXPECTED else 'Pinned llama.cpp/ggml CUDA, full target',
      'profile':s['profile'],'engine':engine,'context':s['context'],'ubatch':32 if s['context']>4096 else 64,
      'moe_cache_mib':1060,'cpu_threads':s['threads'],'kv_type':'f16','model_path':str(model),
      'arithmetic':'GPU experts (RAM backing storage/PCIe)' if s['profile']=='gpu' else 'CPU + CUDA experts',
      'thinking':s['thinking'],'draft':s['draft'],'module':Path(env['LD_PRELOAD']).name if env.get('LD_PRELOAD') else None,
      'approximate':s['profile'] in EXPECTED,'controller':'Volt local orchestration; external llama runtime reused'}
    return argv,env_for(env),info
def build_request(messages, s, *, stream=True, max_tokens=None, continuation=False):
    if not isinstance(messages,list) or not messages:raise InvalidSettings('Нужны текстовые сообщения')
    cleaned=[]
    for m in messages:
        if not isinstance(m,dict) or m.get('role') not in ('user','assistant','system','developer') or not isinstance(m.get('content'),str):
            raise InvalidSettings('Поддерживается только текстовый чат с локальной моделью')
        if len(m['content'])>250000:raise InvalidSettings('Слишком длинное текстовое сообщение')
        cleaned.append({'role':m['role'],'content':m['content']})
    mt=s['max_tokens'] if max_tokens is None else max_tokens
    if type(mt) is not int or not 1<=mt<=s['max_tokens']:raise InvalidSettings('max_tokens превышает выбранный лимит')
    payload={'messages':cleaned,'stream':stream,'stream_options':{'include_usage':True},'cache_prompt':False,'max_tokens':mt,'temperature':s['temperature'],'top_p':s['top_p'],'top_k':s['top_k'],'seed':s['seed'],'repeat_penalty':s['repeat_penalty']}
    if not s['thinking']:
        # Existing stable safety policy strips reasoning or inherited settings.
        payload.update(chat_template_kwargs={'enable_thinking':False,'preserve_thinking':False},reasoning_budget=0,temperature=0,top_k=40)
        if not any(m['role'] in ('system','developer') for m in cleaned):cleaned.insert(0,{'role':'system','content':STABLE_PROMPT})
        if s['profile']=='quality':
            for k in SAMPLING_KEYS:payload[k]=s[k]
    else:
        payload.update(chat_template_kwargs={'enable_thinking':True,'preserve_thinking':False},reasoning_budget=s['reasoning_budget'])
    if continuation:
        if cleaned[-1]['role']!='assistant' or not cleaned[-1]['content']:
            raise InvalidSettings('Для продолжения нужен сохранённый непустой ответ.')
        payload.update(continue_final_message='content',add_generation_prompt=False)
    return payload
