"""All paid model requests MUST pass through this module. No automatic POST retries for paid calls."""
import hashlib,json,sqlite3,time,uuid
from decimal import Decimal, ROUND_CEILING
import requests
from .config import env,csv,path
D=Decimal
SCALE=D(1000000000)

def nano(x): return int((D(str(x))*SCALE).to_integral_value(rounding=ROUND_CEILING))
def db(filename=None):
    c=sqlite3.connect(filename or path('state/budget.sqlite'),timeout=30,isolation_level=None)
    c.execute('PRAGMA journal_mode=WAL')
    c.execute('CREATE TABLE IF NOT EXISTS charges(id TEXT PRIMARY KEY, model TEXT, reserved INTEGER, actual INTEGER, status TEXT, ts REAL)')
    return c

def reserve(model, amount, filename=None, cap=None):
    c=db(filename); key=uuid.uuid4().hex; limit=nano(cap if cap is not None else env('OPENROUTER_MAX_USD','10'))
    try:
        c.execute('BEGIN IMMEDIATE')
        used=c.execute('SELECT COALESCE(SUM(COALESCE(actual,reserved)),0) FROM charges').fetchone()[0]
        if amount<0 or used+amount>limit: raise RuntimeError('OpenRouter budget guard blocked request')
        c.execute('INSERT INTO charges VALUES(?,?,?,?,?,?)',(key,model,amount,None,'pending',time.time())); c.execute('COMMIT'); return key
    except BaseException:
        c.execute('ROLLBACK'); raise
    finally: c.close()

def settle(key, cost, filename=None):
    c=db(filename)
    try:
        if cost is not None and D(str(cost)).is_finite() and D(str(cost))>=0:
            c.execute('UPDATE charges SET actual=?,status=? WHERE id=?',(nano(cost),'reported',key))
        else: c.execute("UPDATE charges SET status='uncertain' WHERE id=?",(key,))
    finally: c.close()

def budget():
    c=db(); row=c.execute('SELECT COALESCE(SUM(COALESCE(actual,reserved)),0),COALESCE(SUM(actual),0),COUNT(*),COALESCE(SUM(CASE WHEN actual IS NULL THEN reserved ELSE 0 END),0) FROM charges').fetchone(); c.close()
    return dict(accounted_usd=row[0]/1e9,reported_usd=row[1]/1e9,requests=row[2],unsettled_reserved_usd=row[3]/1e9,cap_usd=float(env('OPENROUTER_MAX_USD','10')))

def ollama_models():
    j=requests.get(env('OLLAMA_BASE_URL').rstrip('/')+'/api/tags',timeout=15); j.raise_for_status(); return j.json()['models']

def local_choices():
    models=ollama_models(); names=[m['name'] for m in models]
    configured=csv('OLLAMA_MODELS')
    if configured:
        missing=set(configured)-set(names)
        if missing: raise ValueError(f'Configured Ollama models missing: {sorted(missing)}')
        return configured[:int(env('MAX_LOCAL_MODELS','2'))]
    # Prefer plausible instruction models; probe capability before experiment freeze.
    candidates=[m for m in models if not any(t in m['name'].lower() for t in ('embed','bge','rerank','clip','llava','vision','deepseek-r1'))]
    candidates.sort(key=lambda m:(not any(t in m['name'].lower() for t in ('qwen','gemma','mistral','llama','phi')), abs(m.get('size',0)-8e9),m['name']))
    return [m['name'] for m in candidates[:int(env('MAX_LOCAL_MODELS','2'))]]

def catalog():
    r=requests.get('https://openrouter.ai/api/v1/models',timeout=25);r.raise_for_status();return r.json()['data']

def prices(m):
    p=m.get('pricing',{}); required=('prompt','completion')
    if not all(k in p for k in required): raise ValueError('missing price')
    vals={k:D(str(v)) for k,v in p.items() if v is not None}
    if any(not v.is_finite() or v<0 for v in vals.values()): raise ValueError('unknown/variable price')
    # reject additional positive billing types (cache reads and writes conservatively covered separately)
    if any(v>0 for k,v in vals.items() if k not in ('prompt','completion','request','input_cache_read','input_cache_write','internal_reasoning')): raise ValueError('unsupported billing type')
    return vals

def remote_choices():
    if not env('OPENROUTER_API_KEY') or env('OPENROUTER_ENABLED','1')!='1': return []
    verify_key_cap()
    wanted=csv('OPENROUTER_MODELS'); eligible=[]
    for m in catalog():
        try:
            p=prices(m)
            if 'text' not in m.get('architecture',{}).get('output_modalities',[]) or 'text' not in m.get('architecture',{}).get('input_modalities',[]):continue
            if m.get('context_length',0)<4096:continue
            if wanted and m['id'] not in wanted:continue
            if not wanted and (m['id'].endswith(':free') or not any(s in m['id'].lower() for s in ('flash','mini','haiku','small','qwen','deepseek'))):continue
            eligible.append((p['prompt']*3000+p['completion']*256+p.get('request',0),m))
        except (ValueError,TypeError,ArithmeticError):continue
    eligible.sort(key=lambda x:(x[0],x[1]['id']))
    return [x[1] for x in eligible[:int(env('MAX_REMOTE_MODELS','1'))]]

def generate_local(model,messages,max_tokens=256,seed=2027):
    url=env('OLLAMA_BASE_URL').rstrip('/')+'/api/chat'; start=time.perf_counter(); last=None
    for attempt in range(3):
        try:
            r=requests.post(url,json={'model':model,'messages':messages,'stream':False,'options':{'temperature':0,'seed':seed,'num_predict':max_tokens}},timeout=(10,int(env('OLLAMA_TIMEOUT','240'))));r.raise_for_status();j=r.json()
            return {'text':j['message']['content'],'wall_s':time.perf_counter()-start,'provider':'ollama','model':model,'usage':{k:j.get(k) for k in ('prompt_eval_count','eval_count','total_duration','load_duration','prompt_eval_duration','eval_duration','done_reason')},'attempts':attempt+1}
        except (requests.RequestException,KeyError,ValueError) as e: last=type(e).__name__;time.sleep(2**attempt)
    raise RuntimeError(f'Ollama failed: {last}')

def verify_key_cap():
    r=requests.get('https://openrouter.ai/api/v1/key',headers={'Authorization':'Bearer '+env('OPENROUTER_API_KEY')},timeout=15);r.raise_for_status();data=r.json()['data']
    cap=D(env('OPENROUTER_MAX_USD','10'));limit=data.get('limit');remaining=data.get('limit_remaining')
    if limit is None or remaining is None or D(str(limit))>cap or D(str(remaining))>cap or data.get('limit_reset') not in (None,'never'):
        raise RuntimeError('Use a dedicated non-resetting OpenRouter API key with a credit limit at or below configured budget')
    return data

def generate_remote(model,messages,max_tokens=256,seed=2027):
    if env('OPENROUTER_ENABLED','1')!='1' or not env('OPENROUTER_API_KEY'):raise RuntimeError('Remote disabled')
    verify_key_cap()
    p=prices(model); nbytes=len(json.dumps(messages,ensure_ascii=False).encode()); max_tokens=min(max_tokens,int(env('OPENROUTER_MAX_OUTPUT','256')))
    if nbytes>int(env('OPENROUTER_MAX_INPUT_BYTES','24000')):raise ValueError('prompt too large for budget policy')
    # Reserve for full advertised context plus protocol overhead and reasoning, rather than trusting a tokenizer estimate.
    # This is deliberately conservative; the provider-side key cap remains the independent hard boundary.
    upper=int(model['context_length'])+2048
    amount=nano(upper*(p['prompt']+p.get('input_cache_read',0)+p.get('input_cache_write',0)+p['completion']+p.get('internal_reasoning',0))+p.get('request',0))
    key=reserve(model['id'],amount);start=time.perf_counter()
    try:
        r=requests.post('https://openrouter.ai/api/v1/chat/completions',headers={'Authorization':'Bearer '+env('OPENROUTER_API_KEY')},json={'model':model['id'],'messages':messages,'temperature':0,'max_tokens':max_tokens,'seed':seed,'stream':False,'usage':{'include':True},'provider':{'allow_fallbacks':False,'max_price':{'prompt':float(p['prompt']*1000000),'completion':float(p['completion']*1000000),'request':float(p.get('request',0))}}},timeout=(10,180));r.raise_for_status();j=r.json()
        usage=j.get('usage',{});settle(key,usage.get('cost'));return {'text':j['choices'][0]['message']['content'] or '', 'wall_s':time.perf_counter()-start,'provider':'openrouter','model':model['id'],'usage':usage,'request_id':j.get('id'),'reservation_id':key,'finish_reason':j['choices'][0].get('finish_reason')}
    except BaseException:
        # Never release a reservation merely because the HTTP response was lost.
        settle(key,None);raise RuntimeError(f'OpenRouter request failed or uncertain; reservation {key} retained') from None
