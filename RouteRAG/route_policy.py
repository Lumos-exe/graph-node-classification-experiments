"""Single-GPU two-stage LoRA GRPO for the RouteRAG graph/passage policy."""
from collections import Counter
from verify import validate, verify_save
import gzip
import json
import math
import os
import time
import numpy as np
import torch
import pyarrow.parquet as pq
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
from transformers import GenerationConfig
from common import space, write, generation_batch
from objective import advantages, denominators, policy_stats, token_loss, warmup

SYSTEM=('Use explicit <think> reasoning. Retrieve using <search>[graph] query</search>, '
        '<search>[passage] query</search> or both routes inside one search. Retrieved documents follow inside '
        '<information>. End with <answer>one exact category name</answer>.')

def logprobs(lm,prefix,action,with_entropy=False):
    ids=torch.tensor([prefix+action],device=next(lm.parameters()).device)
    logits=lm(input_ids=ids,use_cache=False,logits_to_keep=len(action)+1).logits[0,-len(action)-1:-1]
    if with_entropy:
        return policy_stats(logits, ids[0,-len(action):])
    # Selected log probability without a vocabulary-sized float32 copy of the full sequence.
    return torch.cat([x.float().log_softmax(-1).gather(1,y[:,None]).flatten()
                      for x,y in zip(logits.split(32),ids[0,-len(action):].split(32))])

def rollout_group(model, graph, question, options, sampling, seed, count, timing):
    """Decode active trajectories together. Score only the unpadded generated spans."""
    from interaction import Episode
    torch.manual_seed(seed)
    tok, lm = model.tok, model.lm
    lm.eval()
    device = next(lm.parameters()).device

    def encode(text):
        return tok(text, add_special_tokens=False).input_ids

    def prompt(system, text):
        return encode(tok.apply_chat_template(
            [dict(role='system', content=system), dict(role='user', content=text)],
            tokenize=False, enable_thinking=False, add_generation_prompt=True))

    episodes = [Episode(graph, question, options, sampling) for _ in range(count)]
    prefixes = [prompt(SYSTEM, question)[-4096:]] * count
    # Upstream uses rolling generation contexts but computes gradient scores
    # on the last 2048 prompt tokens and first 4096 response/observation tokens.
    left = prefixes[0][-2048:]
    right = [[] for _ in episodes]
    cfg = GenerationConfig(do_sample=sampling, max_new_tokens=2048,
                           eos_token_id=lm.generation_config.eos_token_id, pad_token_id=tok.pad_token_id,
                           **({'temperature': 1., 'top_p': .95, 'top_k': 0} if sampling else {}))
    eos = cfg.eos_token_id
    ends = set(eos if isinstance(eos, list) else [eos])
    while True:
        active = [i for i, ep in enumerate(episodes) if not ep.done]
        if not active:
            break
        start = time.monotonic()
        width = max(len(prefixes[i]) for i in active)
        pads = [width - len(prefixes[i]) for i in active]
        x = torch.tensor([[tok.pad_token_id]*p + prefixes[i] for i,p in zip(active,pads)], device=device)
        mask = (torch.arange(width, device=device)[None,:] >= torch.tensor(pads, device=device)[:,None]).long()
        with torch.no_grad():
            generated = lm.generate(input_ids=x, attention_mask=mask, generation_config=cfg,
                                    logits_to_keep=1, tokenizer=tok,
                                    stop_strings=['</search>', '</answer>'])[:,width:].tolist()
        timing['generate'] += time.monotonic() - start
        for i, ids in zip(active, generated):
            ep, prefix = episodes[i], prefixes[i]
            end = next((k for k,t in enumerate(ids) if t in ends), None)
            raw = tok.decode(ids if end is None else ids[:end], skip_special_tokens=True)
            reason = 'eos' if end is not None else 'length'
            for tag in ('search', 'answer'):
                stop = '</' + tag + '>'
                if stop in raw:
                    raw = raw.split(stop, 1)[0] + stop
                    reason = tag + '_end'
                    break
            y = encode(raw)
            row = dict(raw=raw, output_tokens=len(y), finish_reason=reason)
            if sampling:
                start = time.monotonic()
                score_prefix = left + right[i]
                scored = y[:4096-len(right[i])]
                right[i].extend(scored)
                with torch.no_grad():
                    old = logprobs(lm, score_prefix, scored).cpu().tolist() if scored else []
                timing['old_lp'] += time.monotonic() - start
                row.update(prefix=score_prefix, action_ids=scored, old_lp=old)
            obs = ep.advance(row)
            if sampling and ep.done and len(scored) < len(y):
                row['score_truncated'] = True
                ep.pred, ep.failure = None, 'answer_outside_training_window'
            if ep.direct and not ep.done:
                prefixes[i] = prompt('Classify the target using the supplied documents. '
                                     'Return one exact category inside <answer>...</answer>.', obs)[-4096:]
            elif not ep.done:
                feedback = encode(obs)
                if sampling:
                    feedback = feedback[:500]
                    right[i].extend(feedback[:4096-len(right[i])])
                prefixes[i] = (prefix + y + feedback)[-4096:]
    return [ep.result() for ep in episodes]


def rollout(model, graph, question, options, sampling, seed=43):
    return rollout_group(model, graph, question, options, sampling, seed, 1, Counter())[0]


def stage_rewards(states,labels,step,switch):
    correct=np.array([s['pred']==label for s,label in zip(states,labels)],dtype=np.float64)
    if step<=switch:return correct
    times=np.array([s['retrieval_seconds'] for s in states])
    p95=np.percentile(times,95)
    scaled=np.minimum(.5,.5*times/p95) if p95>0 else np.where(times>0,.5,0.)
    return correct*(1.+scaled.mean()-scaled)

def prepare_adapter(model):
    cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules=r'.*language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)$',task_type='CAUSAL_LM')
    torch.manual_seed(43)
    lm=model.lm=get_peft_model(model.lm,cfg)
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    lm.enable_input_require_grads()
    return lm


def train(model,work,load_graph):
    rows=pq.read_table(work/'inputs/route_train.parquet').to_pylist()
    rng=np.random.default_rng(43)
    rows=[rows[int(i)] for i in rng.permutation(len(rows))]
    batches=math.ceil(len(rows)/32)
    switch=math.ceil(batches/2)
    n=5
    chunk=generation_batch()
    lm = prepare_adapter(model)
    params=[p for p in lm.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-6)
    scheduler=warmup(opt,batches)
    checkpoint=work/'training.pt'
    last=0
    if checkpoint.exists():
        for gate in (1,2):
            if (work/f'rollout-{gate:03}.json.gz').exists() and not (work/f'passed-{gate}.json').exists():
                raise RuntimeError('Unverified batch, inspect before resuming')
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        set_peft_model_state_dict(lm,state['model'])
        opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        last=state['step']
        assert scheduler.last_epoch==last
        print('RouteRAG restored model and optimizer at batch',last,flush=True)
        del state
    write(work/'training_config.json',dict(seed=43,train_nodes=len(rows),batches=batches,switch_after=switch,group_size=n,
          top_p=.95,entropy=.001,warmup_batches=batches,micro_trajectories=8,interactions=4,final_generation=True,observation_tokens=500,generation_batch=chunk,topk=3,kl=.001,clip=.2,lr=1e-6,lora_rank=16,thinking=False,max_new_tokens=2048))
    for b in range(last,batches):
        space()
        print('RouteRAG training batch',b+1,'of',batches,flush=True)
        timing=Counter()
        if b<2:
            initial={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(lm).items()}
            torch.cuda.reset_peak_memory_stats()
        grads=[]
        lr=opt.param_groups[0]['lr']
        started=time.monotonic()
        block=rows[b*32:(b+1)*32]
        # Same shuffled batch; group graph accesses to keep one resident index.
        block=sorted(block,key=lambda r:r['data_source'])
        states=[]
        labels=[]
        for i,r in enumerate(block):
            name=r['data_source']
            item=work/f'partial-{b+1:03}-{i:02}.json.gz'
            if item.exists():
                with gzip.open(item) as f: saved=json.load(f)
                if saved.get('source') == 'helper':
                    assert b < switch and saved['checkpoint'] == b and saved['seed'] == 43+(32*b+i)*n
                assert all(s['question']==r['prompt'][0]['content'] for s in saved['rows'])
                assert len(saved['rows'])==n and all((s['dataset'],s['node'])==(name,r['extra_info']['index']) for s in saved['rows'])
                states.extend(saved['rows'])
                labels.extend([r['reward_model']['ground_truth']['target'][0]]*n)
                timing.update(saved['timing'])
                continue
            before=timing.copy()
            start=time.monotonic()
            graph,_,options=load_graph(name)
            timing['load']+=time.monotonic()-start
            for j in range(0,n,chunk):
                group=rollout_group(model,graph,r['prompt'][0]['content'],options,True,
                                    43+(32*b+i)*n+j,min(n-j,chunk),timing)
                for s in group:
                    s.update(dataset=name,node=r['extra_info']['index'])
                    states.append(s)
                    labels.append(r['reward_model']['ground_truth']['target'][0])
                    timing['retrieval']+=s['retrieval_seconds']
            del graph,_
            with gzip.open(item.with_suffix('.tmp'),'wt') as f:
                json.dump(dict(rows=states[-n:],timing=dict(timing-before)),f)
            os.replace(item.with_suffix('.tmp'),item)
            print('RouteRAG question',i+1,name,dict(timing),flush=True)
        start=time.monotonic()
        rewards=stage_rewards(states,labels,b+1,switch).reshape(-1,n)
        adv=advantages(rewards).tolist()
        print("learning rate",opt.param_groups[0]["lr"],flush=True)
        if b<2:summary=validate(block,states,labels,rewards,adv,b+1)
        lm.train()
        for lo in range(0,len(states),8*n):
            window=states[lo:lo+8*n]
            opt.zero_grad(set_to_none=True)
            for k,(s,denom) in enumerate(zip(window,denominators(window)),lo):
                for t in s['turns']:
                    prefix,y=t['prefix'],t['action_ids']
                    if not y:continue
                    with torch.no_grad(),lm.disable_adapter():ref=logprobs(lm,prefix,y)
                    new,entropy=logprobs(lm,prefix,y,with_entropy=True)
                    old=torch.tensor(t['old_lp'],device=new.device)
                    loss=token_loss(new,entropy,old,ref,adv[k]).sum()/denom
                    if not torch.isfinite(loss):raise RuntimeError('Non-finite RouteRAG loss')
                    loss.backward()
            grads.append(float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)))
            print('gradient',b+1,len(grads),grads[-1],flush=True)
            opt.step()
        scheduler.step()
        torch.cuda.synchronize()
        timing["update"]=time.monotonic()-start
        with gzip.open(work/f'rollout-{b+1:03}.json.gz.tmp','wt') as f:
            json.dump(dict(states=states,rewards=rewards.tolist()),f)
        os.replace(work/f'rollout-{b+1:03}.json.gz.tmp',work/f'rollout-{b+1:03}.json.gz')
        torch.save(dict(model=get_peft_model_state_dict(lm),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),step=b+1),work/'training.tmp')
        os.replace(work/'training.tmp',checkpoint)
        timing['total']=time.monotonic()-started
        write(work/f'timing-{b+1:03}.json',dict(timing))
        if b<2:
            verify_save(work,b+1,initial,grads,lr,summary,timing)
            del initial
        write(work/'progress.json',dict(stage='route_grpo',batch=b+1,total=batches))
    lm.save_pretrained(work/'final-adapter')
    lm.eval()
