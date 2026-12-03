"""H25 stateless bounded-screening acquisition, no extra model inside hook."""
import math
import re


def _tokens(item):
    text=str(item.get('item_content') or '')
    text=text[:1200]+' '+text[-1200:]+' '+str(item.get('item_features') or '')[:300]
    return set(re.findall(r'[a-zA-Z0-9_]{3,}',text.lower()))


def acquisition_function(input,prediction=None,labeled=None,context=None):
    context=context or {}
    remaining=int(context.get('items_remaining',0))
    needed=int(context.get('labels_remaining',0))
    if needed<=0:
        return False
    if remaining<=needed:
        return True
    # Never reject two consecutive positions. Rejected screening candidates
    # are followed by unconditional acceptance: <=62 calls for31 labels.
    if remaining%2==1:
        return True
    if prediction is None or not math.isfinite(float(prediction)):
        return True
    subject,item=input
    own=[(pair,y) for pair,y in (labeled or []) if pair[0]==subject and
         pair[1].get('benchmark_id')==item.get('benchmark_id')]
    tokens=_tokens(item)
    if tokens:
        for pair,_ in own:
            old=_tokens(pair[1]); union=tokens|old
            if union and len(tokens&old)/len(union)>.95:
                return False
    p=max(.001,min(.999,float(prediction)))
    n=len(own)
    if n>=3 and n%3==0:
        # Contrastive examples identify whether the judge's ranking is useful.
        z=math.log(p/(1-p))
        return bool(p*(1-p)*z*z>=.25)
    # Most early labels target uncertainty about overall ability.
    return bool(4*p*(1-p)>=.64)
