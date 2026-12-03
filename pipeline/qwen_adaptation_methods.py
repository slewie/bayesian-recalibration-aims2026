"""Frozen prompt/readout methods for a paired 2x2 development experiment."""
import json
import math

LIMITS=((12000,320,1600),(8000,240,1000),(4000,160,700),(2000,96,400),(1000,48,240),(500,24,120))


def token_ids(tokenizer,messages):
    ids=tokenizer.apply_chat_template(messages,tokenize=True,return_dict=False,
                                      add_generation_prompt=True,enable_thinking=False,preserve_thinking=False)
    assert isinstance(ids,list) and all(isinstance(v,int) for v in ids)
    return ids


def dynamic_messages(api,tokenizer,inputs,evidence):
    for query_chars,example_chars,extra_chars in LIMITS:
        messages=api.make_messages(inputs,evidence,query_chars,example_chars,extra_chars)
        if len(token_ids(tokenizer,messages))<=4096:
            return messages
    raise ValueError('Dynamic prompt does not fit')


def fixed_core(api,tokenizer,inputs):
    for query_chars,_,extra_chars in LIMITS:
        messages=api.make_messages(inputs,[],query_chars,320,extra_chars)
        if len(token_ids(tokenizer,messages))<=2300:
            return json.loads(messages[1]['content'])
    raise ValueError('Fixed query core does not fit')


def fixed_messages(api,tokenizer,inputs,evidence):
    core=fixed_core(api,tokenizer,inputs)
    for example_chars in (320,240,160,96,48,24,0):
        messages=api.make_messages(inputs,evidence,12000,example_chars,1600)
        body=json.loads(messages[1]['content'])
        body['target_system']=core['target_system']
        body['query']=core['query']
        if example_chars==0:
            body['revealed_examples']=[{'success':entry['success']} for entry in body['revealed_examples']]
        messages[1]['content']=json.dumps(body,ensure_ascii=False,separators=(',',':'))
        if len(token_ids(tokenizer,messages))<=4096:
            return messages
    raise ValueError('Fixed-query evidence does not fit')


def logit(p):
    p=max(.001,min(.999,float(p)))
    return math.log(p/(1-p))


def sigmoid(z):
    if z>=0:
        return 1/(1+math.exp(-z))
    e=math.exp(z)
    return e/(1+e)


def offset(base_probabilities,labels):
    """MAP intercept with N(0,1) prior; fixed BEFORE observing study scores."""
    assert len(base_probabilities)==len(labels)
    if not labels:
        return 0.
    logits=[logit(p) for p in base_probabilities]
    delta=0.
    for _ in range(30):
        probabilities=[sigmoid(u+delta) for u in logits]
        gradient=delta+sum(p-float(y) for p,y in zip(probabilities,labels))
        curvature=1+sum(p*(1-p) for p in probabilities)
        step=gradient/curvature
        delta=max(-6.,min(6.,delta-step))
        if abs(step)<1e-10:
            break
    return delta


def adjusted(query_probability,base_probabilities,labels):
    return sigmoid(logit(query_probability)+offset(base_probabilities,labels))
