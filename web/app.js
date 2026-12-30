"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const fields = ["profile","model","context","thinking","reasoning_budget","max_tokens","timeout","temperature","top_p","top_k","seed","repeat_penalty","threads","draft"];
  const ints = new Set(["context","reasoning_budget","max_tokens","timeout","top_k","seed","threads"]);
  const numeric = new Set(["temperature","top_p","repeat_penalty"]);
  const sampling = {temperature:0,top_p:0.95,top_k:40,seed:42,repeat_penalty:1};
  const defaults = {profile:"stable",model:"gemma",context:4096,thinking:false,reasoning_budget:64,max_tokens:2048,timeout:600,...sampling,threads:6,draft:"mtp"};
  const labels = {idle:"Не запущен",cooling:"Охлаждение",loading:"Загрузка",ready:"Готов",generating:"Генерация",stopping:"Остановка",error:"Ошибка"};
  const draftLabels = {mtp:"MTP · ассистент",none:"Без ассистента",off:"Выключено",auto:"Автоматически"};
  const state = {caps:null,saved:null,settingsInfo:null,status:null,dirty:false,inflight:false,chatBusy:false,actionBusy:false,saving:false,initialized:false,connected:false,activeView:"chat",lastMetrics:null,toastTimer:null,historyEpoch:0,lastAssistant:null,streamStatus:"",streamHasOutput:false,streamMeasured:false};
  const format = (v, d=0) => v !== null && v !== undefined && v !== "" && Number.isFinite(Number(v)) ? Number(v).toLocaleString("ru-RU",{minimumFractionDigits:d,maximumFractionDigits:d}) : "—";
  const fmtSec = v => (v !== null && v !== undefined && Number.isFinite(Number(v))) ? (v>=60000 ? format(v/60000,1)+" мин" : format(v/1000,2)+" с") : "—";
  const exists = v => v !== null && v !== undefined && v !== "";
  function n(v){return exists(v)&&Number.isFinite(Number(v)) ? Number(v):null;}
  function set(id, text){ $(id).textContent=exists(text)?String(text):"—"; }
  function show(id, visible){$(id).hidden=!visible;}
  function toast(message,error=false){
    const t=$("toast"); clearTimeout(state.toastTimer); t.textContent=String(message); t.classList.toggle("error",error); t.hidden=false;
    state.toastTimer=setTimeout(()=>{t.hidden=true;},4500);
  }
  function showChatError(message){set("chatErrorText",message);show("chatError",true);}
  function settingsError(message){set("settingsError",message);show("settingsError",!!message);}
  async function json(path, method="GET", body){
    const opts={method,cache:"no-store",credentials:"same-origin",headers:{"Accept":"application/json"}};
    if(method==="POST"){opts.headers["Content-Type"]="application/json";opts.body=JSON.stringify(body??{});}
    let res;
    try{res=await fetch(path,opts);}catch{throw new Error("Нет связи с локальной панелью. Проверьте запуск.");}
    let data;
    try{data=await res.json();}catch{throw new Error("Некорректный ответ панели (HTTP "+res.status+").");}
    if(!res.ok||data.error){const msg=typeof data.error==="string"?data.error:data.error?.message;throw new Error(msg||data.message||"Запрос не выполнен (HTTP "+res.status+").");}
    return data;
  }
  function getProfile(id=$("profile").value){return (state.caps?.profiles||[]).find(x=>x.id===id);}
  function getModel(id=$("model").value){return (state.caps?.models||[]).find(x=>x.id===id);}
  function optValue(o){return (o&&typeof o==="object") ? String(o.value??o.id??""):String(o);}
  function optLabel(o,kind){return (o&&typeof o==="object") ? String(o.label??o.name??o.value??o.id??"") : (kind==="draft"?draftLabels[o]||String(o):String(o));}
  function options(id,values,value,kind){
    const sel=$(id), frag=document.createDocumentFragment(), cur=String(value??"");
    for(const o of values){const el=document.createElement("option");el.value=optValue(o);el.textContent=optLabel(o,kind);frag.append(el);}
    sel.replaceChildren(frag);
    if([...sel.options].some(x=>x.value===cur))sel.value=cur;
    else if(sel.options.length)sel.selectedIndex=0;
  }
  function createOptions(){
    options("model",(state.caps.models||[]).map(x=>({value:x.id,label:x.label??x.id})),state.saved?.model??defaults.model);
    options("profile",(state.caps.profiles||[]).map(x=>({value:x.id,label:x.label??x.id})),state.saved?.profile??defaults.profile);
  }
  function contextSpec(p){
    let list=(p?.contexts||[4096]).map(Number).filter(x=>Number.isFinite(x)).sort((a,b)=>a-b);
    if(!list.length)list=[4096];
    const max=n(p?.contextMax)??Math.max(...list);
    // Only the active stable profile exposes aligned custom context. Other
    // profiles retain the exact advertised presets to avoid untested choices.
    const custom=(p?.customContext===true||p?.custom_context===true||(p?.id==="stable"&&max>4096))&&max>Math.min(...list);
    return {list,min:Math.min(...list),max,custom,step:n(p?.contextStep??p?.context_step)??256};
  }
  function contextUI(p){
    const spec=contextSpec(p), inp=$("context"), old=n(inp.value);
    inp.min=spec.min;inp.max=spec.max;inp.step=spec.step;
    inp.disabled=!spec.custom;
    const valid=spec.custom ? old!==null&&old>=spec.min&&old<=spec.max&&(old-spec.min)%spec.step===0 : spec.list.includes(old);
    if(!valid)inp.value=spec.list[0];
    const current=n(inp.value);
    const frag=document.createDocumentFragment();
    for(const c of spec.list){
      const b=document.createElement("button");b.type="button";b.dataset.context=String(c);
      b.textContent=c%1024===0?(c/1024)+"K":format(c);
      b.setAttribute("aria-label",format(c)+" токенов");
      b.classList.toggle("active",c===current);b.setAttribute("aria-pressed",String(c===current));
      b.disabled=spec.list.length===1;
      b.addEventListener("click",()=>{inp.value=String(c);updateContextHint();edit();});
      frag.append(b);
    }
    $("contextPresets").replaceChildren(frag);
    set("contextHint",spec.custom?"Проверенные пресеты. Можно указать число от "+format(spec.min)+" до "+format(spec.max)+" с шагом "+spec.step+".":"В этом режиме доступны только указанные пресеты.");
    updateContextHint();
  }
  function updateContextHint(){
    const p=getProfile(),spec=contextSpec(p),val=n($("context").value);
    for(const b of $("contextPresets").children){const active=n(b.dataset.context)===val;b.classList.toggle("active",active);b.setAttribute("aria-pressed",String(active));}
    let warn="";
    if(val!==null&&val>4096){
      if(val>=16384)warn="16K: полный длинный вход в локальном тесте занял около 8 минут. Тайм-аут рекомендуется от 600 секунд.";
      else if(val===8192)warn="8K: полный длинный вход в локальном тесте занял около 4 минут.";
      else warn="Промежуточный размер: допустимая настройка, не отдельный проверенный пресет. Длинный вход может потребовать несколько минут.";
      if(!spec.list.includes(val))warn+=" Использование памяти может отличаться.";
    }
    set("contextWarning",warn);show("contextWarning",!!warn);
    const lim=$("max_tokens");lim.min="16";lim.max=String(Math.min(4096,Math.max(16,(val??4096)-256)));
    const timeoutMin=(val??4096)>=12288?540:(val??4096)>=8192?300:30;
    $("timeout").min=String(timeoutMin);
    set("timeoutHint","Ожидание без новых данных. Минимум "+timeoutMin+" секунд для выбранного контекста.");
  }
  function syncCapabilities(){
    const p=getProfile();
    set("modelPath",getModel()?.path??"");
    set("profileDescription",p?.description??"");
    contextUI(p);
    const thinking=!!p?.thinking;
    $("thinking").disabled=!thinking;
    if(!thinking)$("thinking").checked=false;
    $("reasoning_budget").disabled=!thinking||!$("thinking").checked;
    $("reasoning_budget").min="16";$("reasoning_budget").max="256";
    if(!thinking)$("reasoning_budget").value=String(defaults.reasoning_budget);
    set("thinkingHint",thinking?"Доступен в этом режиме":"Выключено в этом режиме");
    const free=!!p?.sampling;
    for(const [k,v] of Object.entries(sampling)){$(k).disabled=!free;if(!free)$(k).value=String(v);}
    set("samplingBadge",free?"Настраивается":"Фиксировано");
    set("samplingHint",free?"Параметры используются при следующем запросе.":"Детерминированный профиль. Параметры закреплены для проверенного режима.");
    const th=p?.threadOptions?.length?p.threadOptions:[6], dr=p?.draftOptions?.length?p.draftOptions:["mtp"];
    options("threads",th,$("threads").value||String(defaults.threads),"threads");
    options("draft",dr,$("draft").value||defaults.draft,"draft");
    $("threads").disabled=th.length<2;$("draft").disabled=dr.length<2;
    set("hardwareHint",th.length<2&&dr.length<2?"Потоки и draft закреплены проверенным профилем.":"Можно выбрать только поддерживаемые параметры режима.");
  }
  function fill(settings){
    if(!settings)return;
    for(const k of fields){
      if(k==="thinking"){$(k).checked=!!settings[k];continue;}
      if(k==="threads"||k==="draft")continue;
      if(exists(settings[k]))$(k).value=String(settings[k]);
    }
    const p=getProfile();
    options("threads",p?.threadOptions?.length?p.threadOptions:[6],settings.threads??6,"threads");
    options("draft",p?.draftOptions?.length?p.draftOptions:["mtp"],settings.draft??"mtp","draft");
    syncCapabilities();state.dirty=false;settingsError("");setButtons();
  }
  function collect(){
    const v={};
    for(const k of fields){
      const el=$(k);
      if(k==="thinking")v[k]=!!el.checked;
      else if(ints.has(k)||numeric.has(k))v[k]=n(el.value);
      else v[k]=el.value;
    }
    const p=getProfile();
    if(!p?.thinking){v.thinking=false;v.reasoning_budget=defaults.reasoning_budget;}
    if(!p?.sampling)Object.assign(v,sampling);
    return v;
  }
  function same(a,b){
    if(!a||!b)return false;
    return fields.every(k=>a[k]===b[k]||(numeric.has(k)||ints.has(k))&&n(a[k])===n(b[k]));
  }
  function edit(){state.dirty=!same(collect(),state.saved);settingsError("");setButtons();}
  function renderSave(){
    const pending=!!state.settingsInfo?.restart_required||!!state.status?.pending_restart;
    let text=state.saving?"Сохранение…":state.dirty?"Несохранённые изменения":pending?"Нужен перезапуск":"Сохранено";
    if(!state.initialized)text="Загрузка настроек…";
    set("saveState",text);
    set("settingsBadge",state.dirty?"Изменено":pending?"Перезапуск":"ОК");
    show("settingsDot",state.dirty||pending);
    show("restartNotice",pending);
    $("applyBtn").disabled=state.dirty||state.chatBusy||state.actionBusy||state.status?.state==="generating"||!state.settingsInfo?.running;
    $("saveBtn").disabled=!state.initialized||!state.dirty||state.saving;
    $("resetBtn").disabled=!state.dirty||state.saving;
  }
  async function saveSettings(event){
    event.preventDefault();
    if(state.saving||!state.dirty)return;
    const form=$("settingsForm");
    if(!form.reportValidity())return;
    const v=collect(),spec=contextSpec(getProfile());
    if(v.context===null||!spec.custom&&!spec.list.includes(v.context)||spec.custom&&(v.context<spec.min||v.context>spec.max||(v.context-spec.min)%spec.step!==0)){settingsError("Выберите допустимый размер контекста.");return;}
    if(v.max_tokens===null||v.max_tokens<16||v.max_tokens>Math.min(4096,v.context-256)){settingsError("Укажите допустимый лимит ответа с резервом контекста.");return;}
    state.saving=true;renderSave();
    try{
      const data=await json("/api/settings","POST",v);
      state.settingsInfo=data;state.saved={...defaults,...data.settings};fill(state.saved);
      toast(data.restart_required?"Сохранено. Для применения нужен перезапуск.":"Настройки сохранены");
      await refreshStatus();
    }catch(e){settingsError(e.message);}
    finally{state.saving=false;renderSave();}
  }
  function onTab(view){
    state.activeView=view;document.documentElement.dataset.view=view;
    for(const el of document.querySelectorAll(".tab")){
      const active=el.dataset.tab===view;el.classList.toggle("active",active);el.setAttribute("aria-pressed",String(active));
    }
    for(const k of ["chat","settings","overview"])$(k+"Panel").classList.toggle("active",k===view);
    if(view==="chat")scrollBottom(false);
  }
  function bar(id,val,max,level=""){
    const e=$(id);const percent=Number.isFinite(val)&&Number.isFinite(max)&&max>0?Math.max(0,Math.min(100,val/max*100)):null;
    e.firstElementChild.style.width=(percent??0)+"%";e.dataset.level=level;
    if(percent===null){e.removeAttribute("aria-valuenow");e.setAttribute("aria-valuetext","Нет данных");}
    else{e.setAttribute("aria-valuemin","0");e.setAttribute("aria-valuemax","100");e.setAttribute("aria-valuenow",String(Math.round(percent)));e.removeAttribute("aria-valuetext");}
  }
  function renderTelemetry(t={}){
    const cpu=n(t.cpu_c),gpu=n(t.gpu_c),ram=n(t.ram_used_gb),ramTotal=n(t.ram_total_gb),rss=n(t.process_rss_gb),vram=n(t.vram_used_mib),vramTotal=n(t.vram_total_mib),free=n(t.vram_free_mib);
    set("cpuTemp",cpu===null?"—":format(cpu,1)+" °C");set("gpuTemp",gpu===null?"—":format(gpu,1)+" °C");
    bar("cpuBar",cpu,89,cpu===null?"":cpu>=85?"critical":cpu>=72?"warn":"");
    bar("gpuBar",gpu,100,gpu===null?"":gpu>=85?"critical":gpu>=75?"warn":"");
    set("ramUsage",ram===null?"—":format(ram,2)+(ramTotal!==null?" / "+format(ramTotal,1):"")+" GB");
    set("rssUsage",rss===null?"—":format(rss,2)+" GB");
    bar("ramBar",ram,ramTotal,ram===null?"":ram>=19.8?"critical":ram>=17?"warn":"");
    set("vramUsage",vram===null?"—":format(vram)+(vramTotal!==null?" / "+format(vramTotal):"")+" MiB");
    set("vramFree",free===null?"—":format(free)+" MiB");
    bar("vramBar",vram,vramTotal,free===null?"":free<64?"critical":free<160?"warn":"");
    set("telemetryBadge",cpu!==null||ram!==null?"LIVE":"Нет данных");
  }
  function renderBackend(b={}){
    for(const [id,key] of [["backendName","name"],["backendProfile","profile"],["backendArithmetic","arithmetic"],["backendKV","kv_type"]])set(id,b[key]);
    set("backendContext",format(b.context));set("backendBatch",format(b.ubatch));set("backendThreads",format(b.cpu_threads));set("backendCache",exists(b.moe_cache_mib)?format(b.moe_cache_mib)+" MiB":"—");
    set("backendThinking",typeof b.thinking==="boolean"?(b.thinking?"Вкл.":"Выкл."):"—");
    set("backendModel",b.model_path??"");
    set("chatSubtitle","Volt · локальная панель"+(exists(b.context)?" · "+format(b.context)+" tok":""));
  }
  function renderMetrics(m){
    if(!m)return;
    state.lastMetrics=m;
    const pre=n(m.prompt_per_second),de=n(m.predicted_per_second),pn=n(m.prompt_n),dn=n(m.predicted_n);
    set("decodeRate",format(de,1));set("prefillRate",format(pre,1));
    const measured=pre!==null||de!==null;
    set("metricStage",measured?(state.chatBusy&&!state.streamMeasured?"Предыдущий замер":"Последний замер"):"Нет измерений");
    set("inputTokens",format(pn));set("outputTokens",format(dn));set("prefillTime",fmtSec(m.prompt_ms));set("decodeTime",fmtSec(m.predicted_ms));set("cachedTokens",format(m.cache_n));
    const finishes={stop:"Завершено",length:"Лимит вывода",cancel:"Отмена",cancelled:"Отмена",error:"Ошибка",timeout:"Тайм-аут"};
    set("finishReason",exists(m.finish)?(finishes[m.finish]??m.finish):"—");
    const ctx=n(m.context)??n(state.status?.backend?.context);
    const used=pn===null||dn===null?null:pn+dn;
    set("contextUsage",used===null?"—":format(used)+(ctx!==null?" / "+format(ctx):""));
    bar("contextBar",used,ctx,ctx!==null&&used!==null&&used/ctx>=.9?"warn":"");
  }
  function setButtons(){
    const s=state.status?.state||"idle", active=["ready","generating","cooling","loading","stopping"].includes(s);
    $("startBtn").disabled=state.actionBusy||state.dirty||!state.initialized||!state.connected||active;
    $("stopBtn").disabled=state.actionBusy||!active||s==="stopping";
    $("restartBtn").disabled=state.actionBusy||state.dirty||!state.connected||!active||["cooling","loading","stopping","generating"].includes(s)||state.chatBusy;
    $("newChatBtn").disabled=state.actionBusy||state.chatBusy||s==="generating"||!state.initialized;
    const busy=state.chatBusy||s==="generating";
    $("sendBtn").disabled=!state.connected||s!=="ready"||busy||state.actionBusy||!$("message").value.trim();
    $("cancelBtn").hidden=!busy;$("cancelBtn").disabled=state.actionBusy;
    let composerStatus=state.status?.message||labels[s]||s;
    if(s==="ready")composerStatus="Модель готова · "+(state.status?.backend?.context?format(state.status.backend.context)+" tok":"локально");
    if(busy)composerStatus=state.streamStatus||state.status?.message||"Локальный запрос выполняется…";
    if(!state.connected&&!busy)composerStatus="Нет связи с локальной панелью";
    set("composerStatus",composerStatus);
    renderContinue();renderSave();
  }
  function renderStatus(status){
    if(!status)return;
    state.status=status;state.connected=true;const s=status.state||"idle";
    if(!state.chatBusy&&s!=="generating")state.streamHasOutput=false;
    $("topStatus").dataset.state=s;set("stateLabel",labels[s]??s);$("topStatus").title=status.message??"";
    renderTelemetry(status.telemetry??{});
    renderBackend(status.backend??{});
    if(status.metrics&&Object.keys(status.metrics).length)renderMetrics(status.metrics);
    renderProgress();setButtons();
  }
  function renderProgress(){
    const progress=state.status?.progress,total=n(progress?.total),processed=n(progress?.tokens);
    const busy=state.chatBusy||state.status?.state==="generating";
    const visible=busy&&!state.streamHasOutput&&total!==null&&total>0;
    show("progressRow",visible);
    if(!visible)return;
    const bar=$("promptProgress");bar.max=total;
    if(processed!==null&&processed>0){
      bar.value=Math.min(processed,total);
      set("progressLabel","Prefill · "+format(Math.min(processed,total))+" / "+format(total)+" tok");
    }else{
      // The backend knows the prompt size but hasn't reported processed
      // tokens. Indeterminate, not a fictional 0% or estimated rate.
      bar.removeAttribute("value");
      set("progressLabel","Prefill · "+format(total)+" tok · прогресс не сообщён");
    }
  }
  async function refreshStatus(){
    if(state.inflight)return;
    state.inflight=true;
    try{renderStatus(await json("/api/status"));}
    catch(e){state.connected=false;if(!state.chatBusy){$("topStatus").dataset.state="error";set("stateLabel","Нет связи");$("topStatus").title=e.message;}setButtons();}
    finally{state.inflight=false;}
  }
  async function refreshSettings(replace=false){
    const data=await json("/api/settings");
    state.settingsInfo=data;
    state.saved={...defaults,...data.settings};
    if(replace||!state.dirty)fill(state.saved);
    else renderSave();
  }
  async function action(name){
    if(state.actionBusy)return;
    if(state.dirty&&(name==="start"||name==="restart")){toast("Сначала сохраните или отмените изменения настроек",true);return;}
    state.actionBusy=true;setButtons();
    try{const data=await json("/api/"+name,"POST");toast(data.message||"Команда принята");await refreshStatus();await refreshSettings(false);if(name==="cancel")set("composerStatus","Запрос на отмену отправлен");}
    catch(e){showChatError(e.message);}
    finally{state.actionBusy=false;setButtons();}
  }
  function nearBottom(){const el=$("messages");return el.scrollHeight-el.scrollTop-el.clientHeight<130;}
  function scrollBottom(force=true){const el=$("messages");if(force||nearBottom())el.scrollTop=el.scrollHeight;}
  // No HTML injection: all model text is textContent. Completed fenced code
  // is broken into PRE elements, never inserted as HTML or executed.
  function renderText(el,value,streaming){
    const text=String(value??"");
    if(streaming||!text.includes("```")){el.textContent=text;return;}
    const fragment=document.createDocumentFragment();let pos=0;const re=/```(?:[^\n]*\n)?([\s\S]*?)```/g;for(const m of text.matchAll(re)){
      if(m.index>pos)fragment.append(document.createTextNode(text.slice(pos,m.index)));
      const pre=document.createElement("pre"),code=document.createElement("code");code.textContent=m[1];pre.append(code);fragment.append(pre);pos=m.index+m[0].length;
    }
    fragment.append(document.createTextNode(text.slice(pos)));el.replaceChildren(fragment);
  }
  const resumableReasons=new Set(["length","cancelled","timeout","error"]);
  function finishReason(value){return value==="cancel"?"cancelled":typeof value==="string"&&value?value:null;}
  function messageFinish(message={}){
    return finishReason(message.finish_reason??message.finish??(message.cancelled?"cancelled":null));
  }
  function finishLabel(reason,limit,kind){
    const labels={stop:"Ответ завершён",length:"Ответ обрезан лимитом вывода",cancelled:"Генерация остановлена",timeout:"Тайм-аут бездействия",error:"Ответ может быть неполным · ошибка"};
    let label=labels[reason]??"Причина завершения не указана";
    if(reason==="length"&&kind==="context")label="Ответ обрезан доступным контекстом";
    if(reason==="length"&&n(limit)!==null)label+=" · "+format(limit)+" tok";
    return label;
  }
  function canResume(ref){
    return !!ref&&ref===state.lastAssistant&&resumableReasons.has(messageFinish(ref.data))&&exists(ref.data.turn_id)&&typeof ref.data.content==="string"&&!!ref.data.content.trim();
  }
  function renderContinue(){
    const ref=state.lastAssistant;if(!ref||!ref.continueBtn)return;
    const visible=canResume(ref)&&!ref.m.classList.contains("streaming");
    ref.continueBtn.hidden=!visible;
    ref.continueBtn.disabled=!visible||!state.connected||state.chatBusy||state.actionBusy||state.status?.state!=="ready";
    ref.continueBtn.title=ref.continueBtn.disabled?"Дождитесь готовности локальной модели":ref.data.limit_kind==="context"?"Продолжить, если в контексте осталось достаточно места":"Добавить продолжение к этому же ответу";
  }
  function setFinish(ref,streaming=false){
    if(!ref.finish)return;
    const reason=messageFinish(ref.data);
    ref.finish.textContent=streaming?"Генерация…":finishLabel(reason,ref.data.output_limit,ref.data.limit_kind);
    ref.finish.dataset.finish=streaming?"streaming":reason??"unknown";
    ref.continueBtn.hidden=true;
    if(ref===state.lastAssistant)renderContinue();
  }
  function messageNode(message,streaming=false){
    const m=document.createElement("article"),user=message.role==="user";
    m.className="msg "+(user?"user":"assistant")+(streaming?" streaming":"");
    const header=document.createElement("div");header.className="msg-head";
    const avatar=document.createElement("span");avatar.className="avatar";avatar.textContent=user?"В":"V";avatar.setAttribute("aria-hidden","true");
    const name=document.createElement("span");name.textContent=user?"Вы":"Volt";header.append(avatar,name);m.append(header);
    const details=document.createElement("details");details.className="reasoning";details.hidden=!message.reasoning;
    const summary=document.createElement("summary");summary.textContent="Рассуждения · реально полученный текст";
    const reasoning=document.createElement("div");reasoning.className="reasoning-body";reasoning.textContent=message.reasoning??"";
    details.append(summary,reasoning);m.append(details);
    const content=document.createElement("div");content.className="msg-content";renderText(content,message.content,streaming);m.append(content);
    const ref={m,content,details,reasoning,data:{...message,finish_reason:messageFinish(message)},finish:null,continueBtn:null};
    if(!user){
      const footer=document.createElement("div");footer.className="msg-footer";
      const finish=document.createElement("span");finish.className="msg-finish";finish.setAttribute("role","status");
      const b=document.createElement("button");b.className="btn small continue-btn";b.type="button";b.textContent="Продолжить ответ";b.hidden=true;
      b.addEventListener("click",()=>continueAnswer(ref));footer.append(finish,b);m.append(footer);ref.finish=finish;ref.continueBtn=b;setFinish(ref,streaming);
    }
    return ref;
  }
  async function fetchHistory(preserve=null){
    const epoch=++state.historyEpoch;
    const data=await json("/api/history");
    if(epoch!==state.historyEpoch||state.chatBusy)return false;
    const msgs=(data.messages??[]).filter(msg=>msg.role==="user"||msg.role==="assistant");
    // A disconnected or incomplete stream can outlive its final history
    // write. Never silently replace a visible partial answer with a shorter
    // saved response or the previous turn.
    if(preserve?.data?.content){
      const saved=msgs.at(-1),id=preserve.data.turn_id;
      const matching=saved?.role==="assistant"&&(!exists(id)||String(saved.turn_id)===String(id))&&typeof saved.content==="string"&&saved.content.startsWith(preserve.data.content);
      if(!matching)return false;
    }
    const el=$("messages"),fragment=document.createDocumentFragment();
    if(state.lastAssistant?.continueBtn)state.lastAssistant.continueBtn.hidden=true;
    state.lastAssistant=null;
    for(const msg of msgs){
      const ref=messageNode(msg);fragment.append(ref.m);
      state.lastAssistant=msg.role==="assistant"?ref:null;
    }
    el.querySelectorAll(".msg").forEach(x=>x.remove());el.append(fragment);show("emptyChat",!el.querySelector(".msg"));renderContinue();scrollBottom(true);return true;
  }
  function autosizeMessage(){
    const el=$("message");el.style.height="auto";el.style.height=Math.min(el.scrollHeight,Math.round(window.innerHeight*.28))+"px";setButtons();
  }
  async function newChat(){
    if(state.chatBusy||state.status?.state==="generating")return;
    if(!confirm("Начать новый диалог? Будет очищена только история Volt."))return;
    try{await json("/api/new-chat","POST");await fetchHistory();toast("Новый диалог");}
    catch(e){showChatError(e.message);}
  }
  async function sendChat(event){
    event.preventDefault();
    const text=$("message").value.trim();
    if(!text||!state.connected||state.chatBusy||state.status?.state!=="ready")return;
    if(state.lastAssistant?.continueBtn)state.lastAssistant.continueBtn.hidden=true;
    state.lastAssistant=null;show("emptyChat",false);
    const list=$("messages");list.append(messageNode({role:"user",content:text}).m);
    const assistant=messageNode({role:"assistant",content:"",reasoning:""},true);
    list.append(assistant.m);state.lastAssistant=assistant;
    $("message").value="";autosizeMessage();scrollBottom(true);
    await runStream("/api/chat",{message:text},assistant,false);
  }
  async function continueAnswer(assistant){
    if(!canResume(assistant)||assistant.continueBtn.disabled||state.chatBusy||state.status?.state!=="ready")return;
    await runStream("/api/continue",{turn_id:assistant.data.turn_id},assistant,true);
  }
  async function runStream(path,payload,assistant,continuing){
    if(state.chatBusy||!state.connected||state.status?.state!=="ready")return;
    const original={...assistant.data};
    const prefix=continuing?String(original.content??""):"";
    const reasoningPrefix=continuing?String(original.reasoning??""):"";
    let content=prefix,reasoning=reasoningPrefix,gotDone=false,hadError=false,reason=null;
    let turnId=original.turn_id,outputLimit=original.output_limit,limitKind=original.limit_kind,activeOutputLimit=null;
    state.chatBusy=true;state.streamHasOutput=false;state.streamMeasured=false;state.streamStatus=continuing?"Подготавливаю продолжение…":"Обрабатываю запрос…";
    set("metricStage",state.lastMetrics?"Предыдущий замер":"Нет измерений");
    state.historyEpoch++;show("chatError",false);assistant.m.classList.add("streaming");setFinish(assistant,true);setButtons();
    function mergeFinal(current,base,value){
      if(typeof value!=="string"||(!value&&current))return current;
      if(!continuing||value.startsWith(base))return value;
      // Done usually carries the entire stored message. Also accept
      // an append-only segment for old/mock backends, never dropping the
      // exact original prefix or duplicating the streamed suffix.
      const suffix=current.slice(base.length);
      if(!suffix||value.startsWith(suffix))return base+value;
      return current;
    }
    function markOutput(){
      if(!state.streamHasOutput){
        state.streamHasOutput=true;
        state.streamStatus="Генерирую ответ…"+(activeOutputLimit!==null?" · лимит "+format(activeOutputLimit)+" tok":"");
        renderProgress();setButtons();
      }
    }
    function consume(event){
      const e=event;if(!e||!e.type)return;const follow=nearBottom();
      if(exists(e.turn_id))turnId=e.turn_id;
      if(exists(e.output_limit)){outputLimit=e.output_limit;activeOutputLimit=n(e.output_limit);}
      if(exists(e.limit_kind))limitKind=e.limit_kind;
      if(e.type==="status"){
        state.streamStatus=(state.streamHasOutput?"Генерирую ответ…":(continuing?"Подготавливаю продолжение…":"Обрабатываю запрос…"))+(activeOutputLimit!==null?" · лимит "+format(activeOutputLimit)+" tok":"");
        renderProgress();setButtons();
      }
      else if(e.type==="delta"){if(typeof e.content==="string"&&e.content.length){markOutput();content+=e.content;renderText(assistant.content,content,true);}}
      else if(e.type==="reasoning"){if(typeof e.content==="string"&&e.content.length){markOutput();reasoning+=e.content;assistant.reasoning.textContent=reasoning;assistant.details.hidden=!reasoning;}}
      else if(e.type==="metrics"){state.streamMeasured=true;renderMetrics(e.metrics);}
      else if(e.type==="done"){
        gotDone=true;reason=finishReason(e.finish_reason??e.finish);
        if(typeof e.message==="string"){
          // Real done.message is a human-readable status, not model text.
          // Only the old reason-less mock protocol used a string answer.
          if(!reason&&!continuing&&!content)content=e.message;
        }
        else if(e.message&&typeof e.message==="object"){
          if(exists(e.message.turn_id))turnId=e.message.turn_id;
          if(exists(e.message.output_limit))outputLimit=e.message.output_limit;
          if(exists(e.message.limit_kind))limitKind=e.message.limit_kind;
          reason=reason??messageFinish(e.message);
          content=mergeFinal(content,prefix,e.message.content);
          reasoning=mergeFinal(reasoning,reasoningPrefix,e.message.reasoning);
        }
      }
      else if(e.type==="error"){hadError=true;reason=finishReason(e.finish_reason??e.finish)??reason;showChatError(typeof e.error==="string"?e.error:e.error?.message??"Ошибка генерации");}
      if(follow)scrollBottom(true);
    }
    try{
      const res=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json","Accept":"text/event-stream"},cache:"no-store",credentials:"same-origin",body:JSON.stringify(payload)});
      if(!res.ok){
        let data;try{data=await res.json();}catch{}
        throw new Error(typeof data?.error==="string"?data.error:data?.error?.message||data?.message||"Ошибка генерации (HTTP "+res.status+").");
      }
      if(!res.body)throw new Error("Потоковый ответ недоступен.");
      const reader=res.body.getReader(),decoder=new TextDecoder();let buffer="";
      let dataLines=[];
      const lineHandler=line=>{
        if(line.endsWith("\r"))line=line.slice(0,-1);
        if(!line){
          if(dataLines.length){const value=dataLines.join("\n");dataLines=[];if(value==="[DONE]"){gotDone=true;}else{try{consume(JSON.parse(value));}catch(e){hadError=true;showChatError("Некорректное событие потока.");}}}
        }else if(line.startsWith("data:"))dataLines.push(line.slice(5).replace(/^ /,""));
      };
      while(true){const {done,value}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});let index;while((index=buffer.indexOf("\n"))>=0){lineHandler(buffer.slice(0,index));buffer=buffer.slice(index+1);}}
      buffer+=decoder.decode();if(buffer)lineHandler(buffer);lineHandler("");
      if(!gotDone&&!hadError)throw new Error("Поток закрыт без подтверждения завершения. Ответ может быть неполным.");
    }catch(e){hadError=true;showChatError(e.message||"Соединение с моделью потеряно.");}
    finally{
      state.chatBusy=false;state.streamStatus="";state.streamHasOutput=true;renderProgress();
      const appended=content!==prefix||reasoning!==reasoningPrefix;
      // A refused Continue (e.g. no context room) must retain the old
      // answer and its original length/cancelled label.
      if(continuing&&!appended&&!gotDone)assistant.data=original;
      else assistant.data={...original,role:"assistant",content,reasoning,turn_id:turnId,output_limit:outputLimit,limit_kind:limitKind,finish_reason:reason??(hadError||!gotDone?"error":null)};
      assistant.m.classList.remove("streaming");renderText(assistant.content,assistant.data.content,false);assistant.reasoning.textContent=assistant.data.reasoning??"";assistant.details.hidden=!assistant.data.reasoning;
      if(!assistant.data.content&&!assistant.data.reasoning)assistant.content.textContent=hadError?"Ответ не получен.":"Генерация завершена без текста.";
      setFinish(assistant);setButtons();await refreshStatus();
      if(gotDone||hadError){
        try{
          const synced=await fetchHistory(assistant);
          if(!synced&&assistant.data.content)toast("История пока не подтвердила сохранение. Видимый ответ оставлен без изменений.",true);
        }catch{if(assistant.data.content)toast("Не удалось сверить историю. Частичный текст оставлен на экране.",true);}
        if(!continuing&&hadError&&!exists(turnId)&&!content&&!reasoning){$("message").value=payload.message??"";autosizeMessage();}
      }
    }
  }
  function bind(){
    for(const el of document.querySelectorAll(".tab"))el.addEventListener("click",()=>onTab(el.dataset.tab));
    $("settingsForm").addEventListener("submit",saveSettings);
    $("resetBtn").addEventListener("click",()=>fill(state.saved));
    $("profile").addEventListener("change",()=>{syncCapabilities();edit();});
    $("model").addEventListener("change",()=>{set("modelPath",getModel()?.path??"");edit();});
    $("context").addEventListener("input",()=>{updateContextHint();edit();});
    $("thinking").addEventListener("change",()=>{$("reasoning_budget").disabled=!$("thinking").checked||!getProfile()?.thinking;edit();});
    for(const k of fields)if(!["profile","model","context","thinking"].includes(k))$(k).addEventListener("input",edit);
    for(const [id,a] of [["startBtn","start"],["stopBtn","stop"],["restartBtn","restart"],["applyBtn","restart"],["cancelBtn","cancel"]])$(id).addEventListener("click",()=>action(a));
    $("dismissError").addEventListener("click",()=>show("chatError",false));
    $("newChatBtn").addEventListener("click",newChat);
    $("chatForm").addEventListener("submit",sendChat);
    $("message").addEventListener("input",autosizeMessage);
    $("message").addEventListener("keydown",event=>{if(event.key==="Enter"&&!event.shiftKey&&!event.isComposing&&!$("sendBtn").disabled){event.preventDefault();$("chatForm").requestSubmit();}});
    for(const el of document.querySelectorAll("[data-prompt]"))el.addEventListener("click",()=>{$("message").value=el.dataset.prompt;autosizeMessage();$("message").focus();});
    window.addEventListener("resize",()=>{if(window.innerWidth<=1050&&state.activeView==="chat")scrollBottom(false);});
    window.addEventListener("pageshow",event=>{
      if(event.persisted){refreshStatus();refreshSettings(false).catch(()=>{});if(!state.chatBusy)fetchHistory().catch(()=>{});}
    });
  }
  async function init(){
    bind();onTab("chat");autosizeMessage();
    try{
      const [caps,settings,status]=await Promise.all([json("/api/capabilities"),json("/api/settings"),json("/api/status")]);
      state.caps=caps;state.settingsInfo=settings;state.saved={...defaults,...settings.settings};
      createOptions();state.initialized=true;fill(state.saved);renderStatus(status);await fetchHistory();
    }catch(e){showChatError(e.message);settingsError(e.message);set("saveState","Нет связи");}
    setInterval(async()=>{
      await refreshStatus();
      if(!state.initialized){try{
        state.caps=await json("/api/capabilities");state.settingsInfo=await json("/api/settings");
        state.saved={...defaults,...state.settingsInfo.settings};createOptions();state.initialized=true;fill(state.saved);await fetchHistory();show("chatError",false);
      }catch{}}
    },1600);
  }
  init();
})();
