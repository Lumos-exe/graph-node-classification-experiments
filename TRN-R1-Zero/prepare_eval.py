"""Audit the finished training run, freeze eval inputs with the official prompt builder."""
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

W=Path(__file__).resolve().parents[1]
R=W/'runs/trn'
O=R/'eval_final_inputs'
NAMES=('amazon-computers','amazon-photo','ogbn-products','ogbn-arxiv','pubmed')
sys.path.insert(0,str(W/'TRN-R1-Zero'))
from trn_r1_zero.prompts import build_training_dataset as builder
from trn_r1_zero.reward.nc import correct_format, extract_solution

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):h.update(buf)
    return h.hexdigest()

def read(p):return json.loads(p.read_text())

def audit():
    metrics=[json.loads(s) for s in (R/'metrics.jsonl').read_text().splitlines()]
    assert [r['batch'] for r in metrics]==list(range(1,120))
    order=read(R/'train_order.json')
    assert len(order)==3785 and sorted(r['row'] for r in order)==list(range(3785))
    sums={k:0 for k in ['prompts','trajectories','updates','correct','valid','truncated']}
    assert len(list(R.glob('rollout_*.json.gz')))==119
    for i,m in enumerate(metrics):
        nodes=order[i*32:(i+1)*32]
        count=len(nodes)
        assert all(math.isfinite(x) for x in m.values()) and (m['prompts'],m['trajectories'],m['updates'])==(count,8*count,math.ceil(count/8))
        with gzip.open(R/f'rollout_{i+1:04}.json.gz') as f:roll=json.load(f)
        recs=roll['records']
        assert [(x['dataset'],x['node_id'],x['sample']) for x in recs]==[(n['dataset'],n['node_id'],s) for n in nodes for s in range(8)]
        for row,reward in zip(recs, np.asarray(roll['rewards']).ravel(), strict=True):
            raw = row['raw']
            assert extract_solution(raw) == row['pred']
            correct = correct_format(raw) and row['pred'] == str(row['gold'])
            assert correct == row['correct']
            expected = 10 * row['hardness'] * (0.1 + int(correct)) if correct_format(raw) else 0.
            assert math.isclose(float(reward),expected,rel_tol=1e-5,abs_tol=1e-7)
        for key,field in [('valid','valid'),('correct','correct')]:
            assert sum(bool(x[field]) for x in recs)==m[key]
        assert sum(x['finish_reason']=='length' for x in recs)==m['truncated']
        for k in sums:sums[k]+=m[k]
    for name in NAMES:
        split=read(W/'data/new-splits'/f'{name}.json')
        ids=[r['node_id'] for r in order if r['dataset']==name]
        assert set(ids)==set(split['train_ids']) and len(ids)==len(set(ids)) and not set(ids)&set(split['test_ids'])
    ck=R/'ckpt/final'
    cfg=read(ck/'adapter_config.json')
    assert cfg['r']==16 and cfg['lora_alpha']==32 and cfg['peft_type']=='LORA'
    weights=load_file(ck/'adapter_model.safetensors')
    assert all(torch.isfinite(v).all() for v in weights.values())
    pairs={k.replace('lora_A','lora_B') for k in weights if '.lora_A.' in k}
    assert pairs and pairs=={k for k in weights if '.lora_B.' in k} and len(weights)==2*len(pairs)
    assert all(weights[k].shape[1]==16 for k in pairs) and any(torch.count_nonzero(weights[k]) for k in pairs)
    state=torch.load(ck/'trainer_state.pt',map_location='cpu',weights_only=False)
    assert state['batch']==119 and list(state['perm'])==[n['row'] for n in order]
    opt=state['optimizer']['state']
    assert opt and all(int(v['step'])==sums['updates'] for v in opt.values())
    return dict(**sums,adapter_sha256=digest(ck/'adapter_model.safetensors'),tensor_count=len(weights),batches=119,optimizer_step=sums['updates'])

def prepare():
    O.mkdir(exist_ok=True)
    a=audit()
    (O/'audit.json').write_text(json.dumps(a))
    print('AUDIT',json.dumps(a),flush=True)
    tokenizer=AutoTokenizer.from_pretrained(W/'models/Qwen3.5-4B',local_files_only=True)
    labels={}
    counts={}
    config=read(R/'config.json')
    assert config['reward_input']=='completion_only'
    assert config['enable_thinking'] is False and config['max_new']==2048 and config['max_prompt']==4096
    for name in NAMES:
        split=read(W/'data/new-splits'/f'{name}.json')
        assert split['seed']==43
        tag=builder.load_tag(str(W/'datasets/trn/tags'/f'{name}.pt'))
        mask=lambda key:builder.mask_to_indices(getattr(tag,key,None))
        assert set(mask('test_mask'))==set(split['test_ids']) and len(set(split['test_ids']))==5000
        assert set(mask('train_mask'))==set(split['train_ids']) and not mask('val_mask')
        opts=read(W/'datasets/common'/name/'label_names.json')
        assert list(tag.label_name)==opts
        labels[name]=opts
        independent={r['node_id']:r['answer'] for r in map(json.loads,(W/'datasets/graph_cot'/name/'data.json').read_text().splitlines()) if r['split']=='test'}
        assert set(independent)==set(split['test_ids'])
        adj=builder.to_adj_list(tag.edge_index,len(tag.raw_texts))
        rng=np.random.default_rng(1024)
        counts[name]=0
        queries={}
        for part,indices in [('train',mask('train_mask')),('test',mask('test_mask'))]:
            for node in indices:
                links=adj[node]
                neighbors=links if len(links)<=3 else [links[i] for i in rng.choice(len(links),size=3,replace=False)]
                if part!='test':continue
                body=builder.build_one_problem(name,node,tag.raw_texts,neighbors,builder.RELATIONS.get(name,'relation'),builder.NODE_TYPES.get(name,'texts'),builder.format_labels(opts),len(opts))
                text=tokenizer.apply_chat_template([{'role':'system','content':builder.SYSTEMS['simple']},{'role':'user','content':body}],tokenize=False,enable_thinking=False,add_generation_prompt=True)
                ids=tokenizer(text,add_special_tokens=False).input_ids
                raw_len=len(ids)
                if raw_len>4096:ids=ids[:2048]+ids[-2048:]
                gold=int(tag.y[node].item())
                assert opts[gold]==independent[node]
                queries[node]=dict(dataset=name,node_id=node,neighbors=neighbors,ids=ids,raw_length=raw_len,gold=gold)
        path=O/(name+'.jsonl.gz')
        with gzip.open(path.with_suffix('.tmp'),'wt',compresslevel=3) as f:
            for node in split['test_ids']:
                print(json.dumps(queries[node],separators=(',',':')),file=f)
                counts[name]+=1
        path.with_suffix('.tmp').replace(path)
        print(name,counts[name],flush=True)
    adapter=O/'adapter'
    adapter.mkdir(exist_ok=True)
    for f in ['adapter_model.safetensors','adapter_config.json']:
        if not (adapter/f).exists():os.link(R/'ckpt/final'/f,adapter/f)
    manifest=dict(audit=a,classes=labels,counts=counts,hashes={str(p.relative_to(O)):digest(p) for p in sorted(O.glob('*.jsonl.gz'))+sorted(adapter.iterdir())},max_new=2048,max_input=4096,thinking=False,decode='greedy',split_seed=43,neighbor_seed=1024,base_hashes={p.name:digest(p) for p in sorted((W/'models/Qwen3.5-4B').glob('*.safetensors'))})
    assert manifest['base_hashes']
    (O/'manifest.tmp').write_text(json.dumps(manifest))
    (O/'manifest.tmp').replace(O/'manifest.json')
if __name__=='__main__':prepare()
