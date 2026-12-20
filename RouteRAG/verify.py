import json
import torch, gzip, math, hashlib
from common import write


def validate(block, states, labels, rewards, adv, step):
    assert len(block)==32 and len(states)==len(labels)==160 and rewards.shape==(32,5)
    seen=set()
    calls=tokens=0
    for i,r in enumerate(block):
        key=(r['data_source'],r['extra_info']['index'])
        assert key not in seen and r['extra_info']['split']=='train'
        seen.add(key)
        for j in range(5):
            k=i*5+j
            s=states[k]
            assert (s['dataset'],s['node'])==key
            assert labels[k]==r['reward_model']['ground_truth']['target'][0]
            assert rewards[i,j]==float(s['pred']==labels[k])
            assert 1<=len(s['turns'])<=5 and 0<=s['interactions']<=4
            assert math.isfinite(s['retrieval_seconds']) and s['retrieval_seconds']>=0
            assert abs(s['retrieval_seconds']-sum(t.get('search_seconds',0) for t in s['turns']))<1e-5
            for n,t in enumerate(s['turns']):
                assert len(t['old_lp'])==len(t['action_ids'])<=t['output_tokens']
                assert all(math.isfinite(v) for v in t['old_lp'])
                assert 0<len(t['prefix']) and len(t['prefix'])+len(t['action_ids'])<=6144
                tokens+=len(t['action_ids'])
                if 'documents' in t:
                    assert n<4 and len(t['documents'])<=3 and 'query' in t
                    calls+=1
    assert tokens and all(math.isfinite(x) for x in adv)
    assert torch.allclose(torch.tensor(adv).view(32,5).sum(1),torch.zeros(32),atol=1e-4)
    return dict(nodes=len(seen),trajectories=len(states),tokens=tokens,searches=calls,step=step)
def verify_save(work,b,initial,grads,lr,summary,timing):
    path=work/'training.pt'
    z=torch.load(path,map_location='cpu',weights_only=True)
    assert z['step']==z['scheduler']['last_epoch']==b
    assert len(grads)==4 and max(grads)>0 and all(math.isfinite(g) for g in grads)
    assert abs(lr-(b-1)*1e-6/119)<1e-16
    assert abs(z['optimizer']['param_groups'][0]['lr']-b*1e-6/119)<1e-16
    stats=z['optimizer']['state']
    assert stats and all(int(x['step'])==4*b for x in stats.values())
    assert all(torch.isfinite(x[k]).all() for x in stats.values() for k in ('exp_avg','exp_avg_sq'))
    assert any(x['exp_avg_sq'].max()>0 for x in stats.values())
    assert initial.keys()==z['model'].keys() and all(torch.isfinite(p).all() for p in z['model'].values())
    changed=sum(not torch.equal(p,z['model'][k]) for k,p in initial.items())
    assert (changed==0 if b==1 else changed>0)
    with gzip.open(work/f'rollout-{b:03}.json.gz') as f:assert len(json.load(f)['states'])==160
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    write(work/f'passed-{b}.json',dict(**summary,lr=lr,changed=changed,grads=grads,optimizer_steps=b*4,
          seconds=dict(timing),peak_mib=torch.cuda.max_memory_allocated()/2**20,
          sha256=digest))
    print('VERIFIED',b,summary,changed,flush=True)
