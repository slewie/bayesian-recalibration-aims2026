"""H22 experimental posterior inference over Qwen judge reliability."""
import importlib.util
import json
from functools import lru_cache
from pathlib import Path


def _load(name,file):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).parent/file)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_backbone=_load('_h22_backbone','qwen_backbone.py')
_bayes=_load('_h22_bayes','bayes_portfolio.py')


@lru_cache(maxsize=2048)
def _zero(serialized):
    return _backbone._uncalibrated_predict(json.loads(serialized),[])


def predict(input,labeled=None):
    if _backbone._SMOKE:
        return .5
    subject,item=input
    own=[(pair,int(label)) for pair,label in (labeled or [])
         if pair[0]==subject and pair[1].get('benchmark_id')==item.get('benchmark_id')]
    def zero(pair):
        return _zero(json.dumps(pair,sort_keys=True,ensure_ascii=False,separators=(',',':')))
    return _bayes.forecast(zero(input),[zero(pair) for pair,_ in own],[y for _,y in own],True)
