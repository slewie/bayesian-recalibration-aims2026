"""Pinned paid Qwen endpoint with a conservative, persistent whole-study budget."""
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def key():
    value = os.environ.get('OPENROUTER_API_KEY', '')
    if not value and (ROOT / '.env').exists():
        for line in (ROOT / '.env').read_text(encoding='utf-8-sig').splitlines():
            left, sep, right = line.partition('=')
            if sep and left.strip() == 'OPENROUTER_API_KEY':
                value = right.strip().strip('"\'')
                break
    if not value:
        raise RuntimeError('OPENROUTER_API_KEY missing; no network request made')
    return value

MODEL='qwen/qwen3.8-27b'
TAG='reka/fp8'
BASE='https://openrouter.ai/api/v1/'
LABELS=tuple('ABCDEFGHIJK')
VALUES=(.02,.1,.2,.3,.4,.5,.6,.7,.8,.9,.98)


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2),encoding='utf-8')
    temp.replace(path)


def decode_logprobs(result):
    import math
    entries=result['choices'][0]['logprobs']['content'][0]['top_logprobs']
    found={entry['token']:float(entry['logprob']) for entry in entries if entry['token'] in LABELS}
    if set(found)!=set(LABELS) or not all(math.isfinite(v) for v in found.values()):
        raise RuntimeError('API did not return all 11 exact letter logprobs; no approximation/fallback used')
    maximum=max(found.values())
    weights=[math.exp(found[letter]-maximum) for letter in LABELS]
    p=sum(w*v for w,v in zip(weights,VALUES))/sum(weights)
    return p,found


class Client:
    def __init__(self,root,limit=.90):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.limit=Decimal(str(limit))
        if not Decimal('0')<self.limit<=Decimal('.90'):
            raise ValueError('Whole-study ceiling is $0.90, retaining $0.10 safety margin')
        self.credential=key()
        self.lock=threading.Lock()
        self.ledger_path=self.root/'budget.json'
        self.ledger=json.loads(self.ledger_path.read_text()) if self.ledger_path.exists() else {'limit_usd':str(self.limit),'requests':{}}
        assert self.ledger['limit_usd']==str(self.limit),'Budget changed'

    def http(self,path,payload=None):
        body=None if payload is None else json.dumps(payload).encode()
        headers={'Authorization':'Bearer '+self.credential,'Content-Type':'application/json'}
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE+path,data=body,headers=headers),timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f'OpenRouter HTTP {exc.code}; no automatic retry or provider fallback') from None
        except (urllib.error.URLError,TimeoutError):
            raise RuntimeError('OpenRouter network/timeout error; reserved cost retained, no retry') from None

    def preflight(self):
        data=self.http('models/qwen/qwen3.8-27b/endpoints')['data']
        endpoint=next((e for e in data['endpoints'] if e['tag']==TAG and e['status']==0),None)
        if endpoint is None:
            raise RuntimeError('Pinned Reka FP8 endpoint unavailable; refusing provider substitution')
        supported=set(endpoint['supported_parameters'])
        if not {'logprobs','top_logprobs','logit_bias','reasoning','max_tokens'}<=supported:
            raise RuntimeError('Pinned endpoint lacks required readout parameters')
        prices=endpoint['pricing']
        if Decimal(prices['prompt'])>Decimal('.00000005') or Decimal(prices['completion'])>Decimal('.0000025'):
            raise RuntimeError('Pinned endpoint exceeds price ceiling')
        for name in ('request','image','web_search','internal_reasoning'):
            if Decimal(str(prices.get(name) or '0'))!=0:
                raise RuntimeError('Unbudgeted auxiliary price')
        atomic(self.root/'endpoint.json',endpoint)
        return {'model':MODEL,'provider':TAG,'pricing':prices,'supported_logprobs':True}

    def cost(self):
        return sum((Decimal(row.get('actual_usd',row['reserved_usd'])) for row in self.ledger['requests'].values()),Decimal(0))

    def forecast(self,messages):
        payload={'model':MODEL,'messages':messages,'max_tokens':1,'temperature':1,'top_p':1,
                 'logprobs':True,'top_logprobs':20,'logit_bias':{str(i):80 for i in range(32,43)},
                 'reasoning':{'enabled':False},
                 'provider':{'only':[TAG],'allow_fallbacks':False,'require_parameters':True,
                             'max_price':{'prompt':.05,'completion':2.5}}}
        request_hash=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        cache=self.root/'responses'/f'{request_hash}.json'
        with self.lock:
            if cache.exists():
                record=json.loads(cache.read_text())
                if record.get('status')!='valid':
                    raise RuntimeError('Cached failed request; not retried automatically')
                return record
            if request_hash in self.ledger['requests']:
                raise RuntimeError('Unresolved prior request; no duplicate billing')
            # UTF-8 byte count bounds byte-BPE input tokens; reserve generous
            # template overhead and ceiling prices rather than expected tokens.
            upper_tokens=len(json.dumps(messages,ensure_ascii=False).encode())+2048
            reserve=Decimal(upper_tokens)*Decimal('.00000005')+Decimal('.0000025')
            if self.cost()+reserve>self.limit:
                raise RuntimeError('Whole-study budget guard reached before issuing request')
            self.ledger['requests'][request_hash]={'reserved_usd':str(reserve),'status':'pending'}
            atomic(self.ledger_path,self.ledger)
        started=time.monotonic()
        try:
            result=self.http('chat/completions',payload)
            usage=result.get('usage') or {}
            actual=Decimal(str(usage['cost'])) if usage.get('cost') is not None else None
            with self.lock:
                row=self.ledger['requests'][request_hash]
                if actual is not None:
                    row['actual_usd']=str(actual)
                row['status']='received'
                atomic(self.ledger_path,self.ledger)
            if actual is not None and (actual<0 or actual>reserve):
                raise RuntimeError('Reported cost violated reserved ceiling; halting study')
            if (usage.get('completion_tokens_details') or {}).get('reasoning_tokens',0):
                raise RuntimeError('Reasoning tokens returned despite disabled thinking; not a compatible readout')
            p,logprobs=decode_logprobs(result)
            record={'status':'valid','probability':p,'category_logprobs':logprobs,
                    'model':result.get('model'),'provider':result.get('provider'),
                    'usage':usage,'wall_seconds':time.monotonic()-started}
            with self.lock:
                atomic(cache,record)
                self.ledger['requests'][request_hash]['status']='valid'
                atomic(self.ledger_path,self.ledger)
            return record
        except Exception as exc:
            with self.lock:
                self.ledger['requests'][request_hash]['status']='failed'
                atomic(self.ledger_path,self.ledger)
                atomic(cache,{'status':'failed','error_type':type(exc).__name__})
            raise

    def summary(self):
        rows=list(self.ledger['requests'].values())
        known=[Decimal(row['actual_usd']) for row in rows if 'actual_usd' in row]
        return {'requests':len(rows),'actual_known_usd':float(sum(known,Decimal(0))),
                'conservative_charged_usd':float(self.cost()),'limit_usd':float(self.limit),
                'valid':sum(row['status']=='valid' for row in rows)}
