"""Optional first-stage sampling for the tail of a single active batch."""
import gc, gzip, hashlib, json, math, os, time
from collections import Counter
import numpy as np
import torch
import pyarrow.parquet as pq
import common as c
from common import WORK as W, read
import route_policy as rp
from model import Model


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def block_at(b):
    rows=pq.read_table(W/'inputs/route_train.parquet').to_pylist()
    assert len(rows)==3785
    order=np.random.default_rng(43).permutation(len(rows))
    return sorted([rows[int(i)] for i in order[b*32:(b+1)*32]],key=lambda r:r['data_source'])

def probe(model,b):
    j=3
    r=block_at(b)[j]
    path=item(b,j)
    with gzip.open(path) as f:
        saved=json.load(f)['rows']
    assert all(s['node']==r['extra_info']['index'] and s['dataset']==r['data_source'] for s in saved)
    calls=iter((t['query'],t['documents']) for n in range(5) for s in saved for t in s['turns'][n:n+1] if 'query' in t)
    class Replay:
        def search(self,query,num_to_retrieve,return_scores):
            q,docs=next(calls)
            assert q==query and num_to_retrieve==3 and return_scores
            return docs,None
    t=Counter()
    out=rp.rollout_group(model,Replay(),r['prompt'][0]['content'],c.classes(r['data_source']),True,43+(32*b+j)*5,5,t)
    assert next(calls,None) is None and len(saved)==len(out)==5
    count=0
    for a,b in zip(saved,out):
        assert (a['pred'],a['failure'])==(b['pred'],b['failure'])
        for x,y in zip(a['turns'],b['turns'],strict=True):
            assert all(x.get(k)==y.get(k) for k in ('raw','prefix','finish_reason','documents','action_ids','old_lp'))
            count+=len(y['action_ids'])
    print("Verified replay tokens",count,flush=True)


def item(b,i):
    return W/f'partial-{b+1:03}-{i:02}.json.gz'
def step():
    return read(W/'progress.json')['batch'] if (W/'progress.json').exists() else 0
def pending(b,i):
    # The main process can only be on the first missing question. Never
    # publish if it could have reached this item. It alone owns all updates.
    return (b<60 and step()==b and not item(b,i).exists()
            and sum(not item(b,k).exists() for k in range(i))>=2)
def work(b):

    import adapters
    from run import open_graph
    if not pending(b,31):return
    model=Model()
    rp.prepare_adapter(model).eval()
    if b:
        path=W/'training.pt'
        state=torch.load(path,map_location='cpu',weights_only=True)
        assert state['step']==state['scheduler']['last_epoch']==b
        if b<=2:assert read(W/f'passed-{b}.json')['sha256']==sha(path)
        rp.set_peft_model_state_dict(model.lm,state['model'])
        live=rp.get_peft_model_state_dict(model.lm)
        assert live.keys()==state['model'].keys()
        assert all(torch.equal(x.detach().cpu(),state['model'][k]) for k,x in live.items())
        del state,live
    else:
        assert not (W/'training.pt').exists()
    probe(model,b)
    llm=adapters.LocalLLM(model)
    enc=adapters.E5()
    block=block_at(b)
    graph=None
    prev=None
    for i in reversed(range(len(block))):
        r=block[i]
        name=r['data_source']
        if name not in ('pubmed','ogbn-products'):break
        if item(b,i).exists():continue
        if not pending(b,i):break
        timing=Counter()
        if name!=prev:
            graph=None
            gc.collect()
            torch.cuda.empty_cache()
            c.verify_index(name,c.splits(name)[2])
            start=time.monotonic()
            graph=open_graph(c.INDEX/name,llm,enc,[])
            assert len(graph.passage_node_keys)==c.splits(name)[2] and not getattr(graph,'fast_eval',False)
            timing['load']=time.monotonic()-start
            prev=name
        if not pending(b,i):break
        c.space()
        opts=c.classes(name)
        seed=43+(b*32+i)*5
        rows=rp.rollout_group(model,graph,r['prompt'][0]['content'],opts,True,seed,5,timing)
        assert len(rows)==5 and r['extra_info']['split']=='train'
        for s in rows:
            s.update(dataset=name,node=r['extra_info']['index'])
            assert s['question']==r['prompt'][0]['content'] and 1<=len(s['turns'])<=5
            assert all(len(t['action_ids'])==len(t['old_lp']) and all(math.isfinite(x) for x in t['old_lp']) for t in s['turns'])
            timing['retrieval']+=s['retrieval_seconds']
        target=item(b,i)
        tmp=target.with_suffix(f'.{os.getpid()}.tmp')
        with gzip.open(tmp,'wt') as f:
            json.dump(dict(rows=rows,timing=dict(timing),source='helper',seed=seed,checkpoint=b),f)
        try:
            if not pending(b,i):break
            os.link(tmp,target)
        finally:tmp.unlink()
        print('published',b+1,i,name,seed,dict(timing),flush=True)


if __name__ == '__main__':
    if not __debug__ or torch.cuda.device_count()!=1:
        raise RuntimeError('Enable assertions and select a single helper GPU')
    cfg=read(W/'training_config.json')
    c.check_run()
    assert cfg['switch_after']==60 and cfg['group_size']==cfg['generation_batch']==c.generation_batch()==5
    batch=step()
    if batch<60 and item(batch,3).exists():
        work(batch)
