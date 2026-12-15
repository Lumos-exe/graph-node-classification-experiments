"""Evaluate the frozen final TRN adapter on its precomputed, label-free prompt tokens."""
import gzip
import hashlib
import json
import re
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import GenerationConfig
from common import BASE, S, NAMES, Store, classes, finish_scores, read, score_dataset, space, splits, write

INPUT=BASE/'trn/eval_final_inputs'
WORK=BASE/'trn-final'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):h.update(buf)
    return h.hexdigest()

def verify():
    m=read(INPUT/'manifest.json')
    assert (m['split_seed'],m['thinking'],m['max_new'],m['max_input'],m['decode'])==(43,False,2048,4096,'greedy')
    assert m['audit']['adapter_sha256']==m['hashes']['adapter/adapter_model.safetensors']
    for fname,digest in m['hashes'].items():
        assert sha(INPUT/fname)==digest,fname
    modeldir=S/'models/Qwen3.5-4B'
    assert set(m['base_hashes'])=={p.name for p in modeldir.glob('*.safetensors')}
    for fname,digest in m['base_hashes'].items():
        assert sha(modeldir/fname)==digest,fname
    for name in NAMES:
        opts=classes(name)
        _,test,_=splits(name)
        assert m['counts'][name]==len(test)==5000 and opts==m['classes'][name]
        with gzip.open(INPUT/(name+'.jsonl.gz'),'rt') as f:
            rows=(json.loads(line) for line in f)
            for node,r in zip(test,rows,strict=True):
                assert r['dataset']==name and r['node_id']==node and len(r['neighbors'])<=3
                assert 0<=r['gold']<len(opts) and 0<len(r['ids'])<=4096
    return m

def parse(text,opts):
    found=re.search(r'<answer>\s*(.*?)\s*</answer>',text,re.DOTALL)
    answer=found[1].strip() if found else text.strip()
    # Upstream scores case-insensitive exact matches against numeric class IDs.
    legal={str(i):s for i,s in enumerate(opts)}
    return answer,legal.get(answer)
