"""Single-GPU two-stage LoRA GRPO for the RouteRAG graph/passage policy."""
import contextlib
import gzip
import json
import math
import os
import re
import time
import numpy as np
import torch
import pyarrow.parquet as pq
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
from transformers import GenerationConfig
from common import BASE,classes,space,write
from retrieval import parse_answer

SYSTEM=('Use explicit <think> reasoning. Retrieve using <search>[graph] query</search>, '
        '<search>[passage] query</search> or both routes inside one search. Retrieved documents follow inside '
        '<information>. End with <answer>one exact category name</answer>.')

def logprobs(lm,prefix,action):
    ids=torch.tensor([prefix+action],device=next(lm.parameters()).device)
    logits=lm(input_ids=ids,use_cache=False,logits_to_keep=len(action)+1).logits[0,-len(action)-1:-1]
    # Selected log probability without a vocabulary-sized float32 copy of the full sequence.
    return torch.cat([x.float().log_softmax(-1).gather(1,y[:,None]).flatten()
                      for x,y in zip(logits.split(32),ids[0,-len(action):].split(32))])

def rollout(model,graph,question,options,sampling,seed=43):
    torch.manual_seed(seed)
    tok=model.tok
    total_time=0.
    history=tok.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=question)],
                                    tokenize=False,enable_thinking=False,add_generation_prompt=True)
    turns=[]
    pred=None
    failure='turn_limit'
    lm=model.lm
    lm.eval()
    for _ in range(4):
        prefix=tok(history,add_special_tokens=False).input_ids
        if len(prefix)>4096:prefix=prefix[:2048]+prefix[-2048:]
        x=torch.tensor([prefix],device=next(lm.parameters()).device)
        cfg=GenerationConfig(do_sample=sampling,temperature=1.,top_p=1.,top_k=0,max_new_tokens=2048,
                             eos_token_id=lm.generation_config.eos_token_id,pad_token_id=tok.pad_token_id)
        with torch.no_grad():
            y=lm.generate(input_ids=x,attention_mask=torch.ones_like(x),generation_config=cfg,logits_to_keep=1,
                          tokenizer=tok,stop_strings=['</search>','</answer>'])[0,len(prefix):].tolist()
        raw=tok.decode(y,skip_special_tokens=True)
        eos=cfg.eos_token_id
        reason=('eos' if y[-1] in (eos if isinstance(eos,list) else [eos]) else
                'answer_end' if '</answer>' in raw else 'search_end' if '</search>' in raw else 'length')
        row=dict(raw=raw,output_tokens=len(y),finish_reason=reason)
        if sampling:
            with torch.no_grad():old=logprobs(lm,prefix,y).cpu().tolist()
            row.update(prefix=prefix,action_ids=y,old_lp=old)
        turns.append(row)
        history+=raw
        answer=re.search(r'<answer>.*?</answer>',raw,re.S|re.I)
        search=re.search(r'<search>(.*?)</search>',raw,re.S|re.I)
        if answer and (not search or answer.start()<search.start()):
            pred=parse_answer(answer[0],options)
            failure=None if pred is not None else 'invalid_category'
            break
        if not search:
            failure='missing_action_or_answer'
            break
        query=search[1].strip()
        start=time.monotonic()
        docs=graph.search(query,num_to_retrieve=3,return_scores=True)[0] if query else []
        total_time+=time.monotonic()-start
        row.update(query=query,documents=docs)
        history+='\n<information>\n'+'\n'.join(docs)+'\n</information>\n'
    return dict(pred=pred,question=question,turns=turns,retrieval_seconds=total_time,failure=failure,
                interactions=sum('documents' in t for t in turns),
                total_tokens=sum(x['output_tokens'] for x in turns))

def stage_rewards(states,labels,step,switch):
    correct=np.array([s['pred']==label for s,label in zip(states,labels)],dtype=np.float64)
    if step<=switch:return correct
    times=np.array([s['retrieval_seconds'] for s in states])
    p95=np.percentile(times,95)
    scaled=np.minimum(.5,.5*times/p95) if p95>0 else np.where(times>0,.5,0.)
    return correct*(1.+scaled.mean()-scaled)

def train(model,work,load_graph):
    rows=pq.read_table(BASE/'inputs/route_train.parquet').to_pylist()
    rng=np.random.default_rng(43)
    rows=[rows[int(i)] for i in rng.permutation(len(rows))]
    batches=math.ceil(len(rows)/32)
    switch=math.ceil(batches/2)
    n=5
    cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules=r'.*language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)$',task_type='CAUSAL_LM')
    torch.manual_seed(43)
    lm=model.lm=get_peft_model(model.lm,cfg)
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    lm.enable_input_require_grads()
    params=[p for p in lm.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-6)
    checkpoint=work/'training.pt'
    last=0
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        set_peft_model_state_dict(lm,state['model'])
        opt.load_state_dict(state['optimizer'])
        last=state['step']
        print('RouteRAG restored model and optimizer at batch',last,flush=True)
        del state
    write(work/'training_config.json',dict(seed=43,train_nodes=len(rows),batches=batches,switch_after=switch,group_size=n,
          turns=4,topk=3,kl=.001,clip=.2,lr=1e-6,lora_rank=16,thinking=False,max_new_tokens=2048))
    for b in range(last,batches):
        space()
        print('RouteRAG training batch',b+1,'of',batches,flush=True)
        block=rows[b*32:(b+1)*32]
        # Same shuffled batch; group graph accesses to keep one resident index.
        block=sorted(block,key=lambda r:r['data_source'])
        states=[]
        labels=[]
        for i,r in enumerate(block):
            name=r['data_source']
            graph,_,options=load_graph(name)
            for j in range(n):
                s=rollout(model,graph,r['prompt'][0]['content'],options,True,43+(32*b+i)*n+j)
                s.update(dataset=name,node=r['extra_info']['index'])
                states.append(s)
                labels.append(r['reward_model']['ground_truth']['target'][0])
            del graph,_
        rewards=stage_rewards(states,labels,b+1,switch).reshape(-1,n)
        adv=((rewards-rewards.mean(1,keepdims=True))/(rewards.std(1,keepdims=True)+1e-4)).reshape(-1)
        lm.train()
        for lo in range(0,len(states),8*n):
            window=states[lo:lo+8*n]
            opt.zero_grad(set_to_none=True)
            for k,s in enumerate(window,lo):
                for t in s['turns']:
                    prefix,y=t['prefix'],t['action_ids']
                    with torch.no_grad(),lm.disable_adapter():ref=logprobs(lm,prefix,y)
                    new=logprobs(lm,prefix,y)
                    old=torch.tensor(t['old_lp'],device=new.device)
                    ratio=(new-old).exp()
                    policy=-torch.minimum(ratio*adv[k],ratio.clamp(.8,1.2)*adv[k])
                    delta=ref-new
                    loss=(policy+.001*(delta.exp()-delta-1)).sum()/(s['total_tokens']*len(window))
                    if not torch.isfinite(loss):raise RuntimeError('Non-finite RouteRAG loss')
                    loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
        with gzip.open(work/f'rollout-{b+1:03}.json.gz.tmp','wt') as f:
            json.dump(dict(states=states,rewards=rewards.tolist()),f)
        os.replace(work/f'rollout-{b+1:03}.json.gz.tmp',work/f'rollout-{b+1:03}.json.gz')
        torch.save(dict(model=get_peft_model_state_dict(lm),optimizer=opt.state_dict(),step=b+1),work/'training.tmp')
        os.replace(work/'training.tmp',checkpoint)
        write(work/'progress.json',dict(stage='route_grpo',batch=b+1,total=batches))
    lm.save_pretrained(work/'final-adapter')
    lm.eval()
