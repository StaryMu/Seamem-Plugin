"""Durable provider calls, shared rate limits, conservative accounting and replay.

The BEAM bundle's request/response/usage discipline is retained. SQLite makes
limits and the model budget common to build/query processes on one server.
No key, authorization header or environment snapshot is ever persisted.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid

from seamem import ROOT, read, save, sha

class Stopped(RuntimeError):pass

def within(relative):
    p=Path(relative)
    if p.is_absolute() or '..' in p.parts:raise ValueError('Use bundle-relative output paths')
    result=(ROOT/p).resolve()
    if not result.is_relative_to(ROOT):raise ValueError('Output escaped bundle')
    return result

def configured_request(request,profile):
    value=dict(request)
    value['model']=os.environ.get(profile.get('model_env','SEAMEM_MODEL'),profile['model'])
    for field in profile.get('omit',[]):value.pop(field,None)
    for old,new in profile.get('rename',{}).items():
        if old in value:value[new]=value.pop(old)
    value.update(profile.get('parameters',{}))
    # No message, prompt, evidence, source or response-format override is allowed.
    if value['messages']!=request['messages']:raise ValueError('Request content changed')
    return value

@contextmanager
def run_lock(folder):
    """Linux advisory lock is released by the OS even after an abrupt exit."""
    import fcntl
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'run.lock').open('a+') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise Stopped('Another process owns this run directory')
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)

class Calls:
    def __init__(self,config,root,*,sender=None,sleep=time.sleep,clock=time.time):
        self.config=config;self.root=within(root);self.root.mkdir(parents=True,exist_ok=True)
        self.sender=sender;self.sleep=sleep;self.clock=clock
        self.owner=uuid.uuid4().hex;self.lock=threading.RLock();self.clients={}
        self.stopped=threading.Event()
        self.db=within(config['accounting_db']);self.db.parent.mkdir(parents=True,exist_ok=True)
        self.cap=float(config['budget_usd']);self.max_calls=int(config.get('max_physical_calls',200000))
        self.log=self.root/'usage.jsonl';self.root_id=self.root.relative_to(ROOT).as_posix()
        with self.connect() as con:
            con.executescript('''
            CREATE TABLE IF NOT EXISTS budgets (id TEXT PRIMARY KEY, cap REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, pool TEXT, logical TEXT, hash TEXT,
              status TEXT, reserve REAL, charged REAL, input_tokens INTEGER, output_tokens INTEGER,
              sent REAL, owner TEXT, lease REAL, path TEXT, usage_known INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS pools (id TEXT PRIMARY KEY, blocked REAL DEFAULT 0,
              reduced REAL DEFAULT 0, failures INTEGER DEFAULT 0, outage REAL DEFAULT 0,
              probe REAL DEFAULT 0);
            ''')
            old=con.execute('SELECT cap FROM budgets WHERE id=?',(config['budget_group'],)).fetchone()
            if old and old[0]!=self.cap:raise Stopped('Existing budget differs; retain its ledger')
            con.execute('INSERT OR IGNORE INTO budgets VALUES (?,?)',(config['budget_group'],self.cap))
        self.reconcile()

    def connect(self):
        con=sqlite3.connect(self.db,timeout=60)
        con.execute('PRAGMA journal_mode=WAL');con.execute('PRAGMA synchronous=FULL')
        return con

    def emit(self,row):
        with self.lock:
            with self.log.open('ab') as f:
                f.write((json.dumps(row,ensure_ascii=False)+'\n').encode());f.flush();os.fsync(f.fileno())

    def reconcile(self):
        # A successful raw response saved just before a crash is settled without
        # another request. An absent response stays an unknown charged attempt.
        with self.connect() as con:
            prefix=self.root_id+'/'
            rows=con.execute("SELECT id,path FROM calls WHERE substr(logical,1,?)=? AND status='reserved'",(len(prefix),prefix)).fetchall()
        for ident,path in rows:
            folder=within(path);pending=read(folder/'attempt.json')
            response=folder/'response.raw'
            if response.exists():
                http=read(folder/'http.json') if (folder/'http.json').exists() else None
                if http and not 200<=http['status']<300:
                    self.mark_unknown(ident,folder,'interrupted_http_failure')
                    continue
                try:self.settle(ident,folder,json.loads(response.read_bytes()),pending['profile'])
                except Exception: self.mark_unknown(ident,folder,'interrupted_response_requires_review')
            else:self.mark_unknown(ident,folder,'interrupted_unknown_dispatch')

    def mark_unknown(self,ident,folder,reason):
        with self.connect() as con:
            con.execute("UPDATE calls SET status='unknown',lease=0 WHERE id=?",(ident,))
        self.emit(dict(id=ident,status='unknown',usage=None,reason=reason,reservation_retained=True))

    def estimate(self,request):
        import tiktoken
        enc=tiktoken.get_encoding('o200k_base')
        return 3+sum(4+len(enc.encode(m['content'],disallowed_special=())) for m in request['messages'])

    def reserve(self,logical,request,profile,folder,attempt):
        inp=self.estimate(request);out=request.get('max_completion_tokens',request.get('max_tokens'))
        if not isinstance(out,int) or out<=0:raise Stopped('Missing completion cap')
        if inp>profile['input_limit'] or inp+out>profile['context_limit']:
            raise Stopped('Context limit exceeded; request remains unmodified')
        prices=profile['prices_per_million']
        if any(not isinstance(prices[k],(int,float)) or prices[k]<0 for k in ('input','output')):
            raise Stopped('Set actual deployment prices before execution')
        reserve=(inp*1.2*prices['input']+out*prices['output'])/1e6
        pool=profile['pool'];limits=profile['limits'];ident=logical+f'/attempt-{attempt:04d}'
        request_hash=hashlib.sha256(json.dumps(request,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        if inp+out>limits['tpm']:raise Stopped('One request exceeds configured TPM; increase deployment allocation explicitly')
        while True:
            if self.stopped.is_set():raise Stopped('This runner has stopped after a permanent failure')
            if (ROOT/'work/STOP').exists():raise Stopped('STOP file present')
            now=self.clock()
            with self.connect() as con:
                con.execute('BEGIN IMMEDIATE')
                con.execute('INSERT OR IGNORE INTO pools(id) VALUES (?)',(pool,))
                blocked,reduced,failures,outage,probe=con.execute('SELECT blocked,reduced,failures,outage,probe FROM pools WHERE id=?',(pool,)).fetchone()
                if outage and now-outage>self.config['retry']['outage_stop_seconds']:
                    raise Stopped('Provider outage exceeded operating stop')
                total,count=con.execute('SELECT COALESCE(SUM(charged),0),COUNT(*) FROM calls').fetchone()
                if total+reserve>self.cap or count>=self.max_calls:raise Stopped('Conservative budget/call ceiling reached')
                unknown=con.execute("SELECT COUNT(*) FROM calls WHERE usage_known=0 AND status!='reserved'").fetchone()[0]
                if count>=200 and unknown/count>.02:
                    self.stopped.set();raise Stopped('Unknown provider usage exceeds two percent after 200 attempts')
                active=con.execute("SELECT COUNT(*) FROM calls WHERE pool=? AND status='reserved' AND lease>?",(pool,now)).fetchone()[0]
                n,tokens,last=con.execute('SELECT COUNT(*),COALESCE(SUM(input_tokens+output_tokens),0),COALESCE(MAX(sent),0) FROM calls WHERE pool=? AND sent>?',(pool,now-60)).fetchone()
                allowed=not outage or (active==0 and now>=probe)
                tpm=limits['tpm']*(.8 if now<reduced else 1)
                if allowed and now>=blocked and active<limits['inflight'] and n<limits['rpm'] and now>=last+60/limits['rpm'] and tokens+inp+out<=tpm:
                    save(folder/'request.json',request)
                    save(folder/'attempt.json',dict(id=ident,profile=profile,input_reserved=inp,output_reserved=out,
                        reserve_usd=reserve,request_sha256=sha(folder/'request.json')))
                    con.execute('INSERT INTO calls(id,pool,logical,hash,status,reserve,charged,input_tokens,output_tokens,sent,owner,lease,path) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',(ident,pool,logical,request_hash,'reserved',reserve,reserve,inp,out,now,self.owner,now+profile['timeout_seconds']+60,folder.relative_to(ROOT).as_posix()))
                    if outage:con.execute('UPDATE pools SET probe=? WHERE id=?',(now+profile['timeout_seconds']+60,pool))
                    self.emit(dict(id=ident,status='reserved',request_sha256=sha(folder/'request.json'),usage=None,conservative_usd=reserve))
                    return ident
            self.sleep(.2)

    def settle(self,ident,folder,response,profile):
        usage=response.get('usage');choices=response.get('choices') or []
        usage_known=isinstance(usage,dict) and isinstance(usage.get('prompt_tokens'),int) and isinstance(usage.get('completion_tokens'),int)
        content=choices[0].get('message',{}).get('content') if choices else None
        finish=choices[0].get('finish_reason') if choices else None
        prices=profile['prices_per_million']
        amount=(usage['prompt_tokens']*prices['input']+usage['completion_tokens']*prices['output'])/1e6 if usage_known else None
        accepted=bool(content) and finish=='stop' and not choices[0].get('message',{}).get('refusal')
        status='settled' if accepted else 'invalid_response'
        with self.connect() as con:
            if usage_known:
                con.execute('UPDATE calls SET status=?,charged=?,input_tokens=?,output_tokens=?,lease=0,usage_known=1 WHERE id=?',
                    (status,amount,usage['prompt_tokens'],usage['completion_tokens'],ident))
            else:con.execute('UPDATE calls SET status=?,lease=0 WHERE id=?',(status,ident))
            if accepted:con.execute('UPDATE pools SET failures=0,outage=0,probe=0 WHERE id=?',(profile['pool'],))
        row=dict(id=ident,status=status,usage=usage if usage_known else None,usage_unknown=not usage_known,
            conservative_usd=amount,retained_reservation=not usage_known,response_sha256=sha(folder/'response.raw'),finish_reason=finish)
        save(folder/'receipt.json',row);self.emit(row)
        if not accepted:
            self.stopped.set()
            raise Stopped('Incomplete, refused or malformed provider response; retained for review')
        return content

    def send(self,request,profile):
        if self.sender is not None:return self.sender(request,profile)
        # Keys are obtained at dispatch time only. Never copy the environment.
        import httpx
        endpoint=os.environ.get(profile['base_url_env'],'').rstrip('/')
        key=os.environ.get(profile['api_key_env'],'')
        if not endpoint or not key:raise Stopped('Missing endpoint/key environment variables')
        if not endpoint.startswith('https://'):raise Stopped('Provider endpoint must use HTTPS')
        with httpx.Client(timeout=profile['timeout_seconds'],trust_env=bool(profile.get('trust_env',False))) as client:
            response=client.post(endpoint+'/chat/completions',headers={'Authorization':'Bearer '+key},json=request)
        return response.status_code,dict(response.headers),response.content

    def call(self,logical,request,profile):
        logical=self.root_id+'/'+logical
        digest=hashlib.sha256(logical.encode()).hexdigest()
        request_hash=hashlib.sha256(json.dumps(request,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        with self.connect() as con:
            prior=con.execute('SELECT id,hash,status,path FROM calls WHERE logical=? ORDER BY sent,id',(logical,)).fetchall()
        for ident,h,status,path in prior:
            if h!=request_hash:raise Stopped('Resume request differs from recorded request')
            if status=='settled':
                folder=within(path)
                if sha(folder/'request.json')!=read(folder/'attempt.json')['request_sha256']:
                    raise Stopped('Recorded request hash mismatch')
                if not (folder/'receipt.json').exists():
                    self.settle(ident,folder,read(folder/'response.raw'),profile)
                receipt=read(folder/'receipt.json')
                if sha(folder/'response.raw')!=receipt['response_sha256']:raise Stopped('Response hash mismatch')
                return read(folder/'response.raw')['choices'][0]['message']['content']
            if status in ('invalid_response','permanent_error'):raise Stopped('Prior permanent failure requires review')
        attempt=len(prior)
        while True:
            folder=self.root/'calls'/digest/f'attempt-{attempt:04d}'
            ident=self.reserve(logical,request,profile,folder,attempt)
            status=None;headers={};raw=None
            try:
                status,headers,raw=self.send(request,profile)
                # Store the actual response body before parsing or accounting.
                with (folder/'response.raw').open('xb') as f:
                    f.write(raw);f.flush();os.fsync(f.fileno())
                save(folder/'http.json',dict(status=status,headers={k:v for k,v in headers.items() if k.lower() in ('retry-after','x-request-id','request-id','retry-after-ms')}))
                if 200<=status<300:return self.settle(ident,folder,json.loads(raw),profile)
                retry=status in (408,409,425,429) or 500<=status<=599
            except Exception as error:
                # HTTP transport exceptions only. Schema/integrity/programming
                # errors never become retries and never alter a request.
                import httpx
                retry=isinstance(error,(httpx.TransportError,TimeoutError,ConnectionError))
                save(folder/'error.json',dict(error_type=type(error).__name__,retryable=retry))
                if not retry:
                    with self.connect() as con:
                        con.execute("UPDATE calls SET status='permanent_error',lease=0 WHERE id=? AND status='reserved'",(ident,))
                    self.stopped.set()
                    raise
            self.mark_unknown(ident,folder,'provider_failure' if status else 'transport_failure')
            if not retry:
                with self.connect() as con:con.execute("UPDATE calls SET status='permanent_error' WHERE id=?",(ident,))
                self.stopped.set()
                raise Stopped('Provider rejected request; inspect recorded HTTP response')
            now=self.clock();policy=self.config['retry'];delay=policy['retry_seconds']
            with self.connect() as con:
                con.execute('BEGIN IMMEDIATE')
                failures,outage=con.execute('SELECT failures,outage FROM pools WHERE id=?',(profile['pool'],)).fetchone()
                failures+=1
                if status==429:
                    try:delay=max(delay,float(headers.get('retry-after',0)),float(headers.get('retry-after-ms',0))/1000)
                    except (ValueError,TypeError):pass
                    con.execute('UPDATE pools SET blocked=?,reduced=? WHERE id=?',(now+delay,now+600,profile['pool']))
                if failures>=3:
                    delay=max(delay,min(1800,policy['probe_seconds']*2**min(failures-3,3)))
                    con.execute('UPDATE pools SET outage=?,probe=? WHERE id=?',(outage or now,now+delay,profile['pool']))
                con.execute('UPDATE pools SET failures=? WHERE id=?',(failures,profile['pool']))
            self.sleep(delay);attempt+=1

    def summary(self):
        with self.connect() as con:
            rows=con.execute('SELECT status,COUNT(*),SUM(charged),SUM(CASE WHEN usage_known=1 THEN input_tokens ELSE 0 END),SUM(CASE WHEN usage_known=1 THEN output_tokens ELSE 0 END),SUM(CASE WHEN usage_known=0 THEN 1 ELSE 0 END) FROM calls GROUP BY status').fetchall()
        return dict(budget_group=self.config['budget_group'],cap_usd=self.cap,
            conservative_usd=sum(r[2] for r in rows),physical_calls=sum(r[1] for r in rows),
            known_input_tokens=sum(r[3] for r in rows),known_output_tokens=sum(r[4] for r in rows),
            unknown_usage_calls=sum(r[5] for r in rows),
            states=[dict(status=r[0],calls=r[1],usd=r[2],known_input=r[3],known_output=r[4],unknown_usage_calls=r[5]) for r in rows],
            note='Known token totals exclude unknown usage; unknown usage remains null in attempt receipts and retains the full USD reservation.')
