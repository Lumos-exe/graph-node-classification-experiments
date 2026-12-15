"""Search-o1 node classification on a fixed local corpus and held-out node split."""
import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForImageTextToText, GenerationConfig, StoppingCriteriaList, StoppingCriteria
from prompts import get_gpqa_search_o1_instruction, get_task_instruction_multi_choice, get_webpage_to_reasonchain_instruction

G=S=Path(__file__).resolve().parents[1]
ROOT=G/'runs/search_o1'
NAMES=['amazon-computers','amazon-photo','ogbn-products','ogbn-arxiv','pubmed']
BQ,EQ,BR,ER=('<|begin_search_query|>','<|end_search_query|>','<|begin_search_result|>','<|end_search_result|>')
CFG=dict(upstream='c76a700fb2a948039ada577c03b3be958aa57282',model='Qwen3.5-4B',thinking=False,split_seed=43,
         seeds='sha256(43,dataset,ordered nodes,stage,turn)',temperature=.7,top_p=.8,top_k_sampling=20,
         repetition_penalty=1.05,max_turns=10,max_search=5,retrieval_top_k=10,doc_chars=3000,node_chars=2000,
         max_new=2048,max_context=16384,micro_batch=4,shards=2,retriever='e5-base-v2 exact inner product',
         fallback=False,score='last boxed candidate ID or exact candidate name',backbone_training=False)
def read(p):
    return json.loads(p.read_text())
def dump(p,obj):
    tmp=p.with_suffix('.writing')
    with tmp.open('w') as f: json.dump(obj,f,ensure_ascii=False)
    tmp.replace(p)
def trace_seed(*parts):
    data=json.dumps([43,*parts],ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8],'big') % (2**63-1)
def category(text,classes):
    boxes=re.findall(r'\\boxed\{\s*(?:\\(?:text|mathrm)\{([^{}]*)\}|([^{}]*))\s*\}',text)
    if not boxes:return None
    label=''.join(boxes[-1]).strip()
    if label in [str(i) for i in range(len(classes))]:return classes[int(label)]
    return next((c for c in classes if c.casefold()==label.casefold()),None)
def brief(history):
    steps=[f'Step {i+1}: {s}' for i,s in enumerate(history.replace('\n\n','\n').split('\n'))]
    if len(steps)<=5:return '\n\n'.join(steps)
    keep=[]
    for i,s in enumerate(steps):
        if i==0 or i>=len(steps)-4 or BQ in s or BR in s:keep.append(s)
        elif keep[-1]!='...':keep.append('...')
    return '\n\n'.join(keep)
def info(raw):
    for sep in ('**Final Information**','**Modified Reasoning Steps**'):
        if sep in raw:return raw.rsplit(sep,1)[1].strip().strip('`').strip() or 'No helpful information found.'
    return 'No helpful information found.'
class EndQuery(StoppingCriteria):
    def __init__(self,tok,width):
        self.tok,self.width=tok,width
    def __call__(self,ids,scores,**kwargs):
        texts=self.tok.batch_decode(ids[:,max(self.width,ids.shape[1]-24):],skip_special_tokens=False)
        return torch.tensor([EQ in text for text in texts],device=ids.device)
class Engine:
    def __init__(self):
        self.tok=AutoTokenizer.from_pretrained(S/'models/Qwen3.5-4B',local_files_only=True)
        self.tok.padding_side='left'
        self.lm=AutoModelForImageTextToText.from_pretrained(S/'models/Qwen3.5-4B',dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
        self.et=AutoTokenizer.from_pretrained(S/'models/e5-base-v2',local_files_only=True)
        self.e5=AutoModel.from_pretrained(S/'models/e5-base-v2',dtype=torch.bfloat16,local_files_only=True).to('cuda').eval()
    def chat(self,body):
        return self.tok.apply_chat_template([{'role':'user','content':body}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    @torch.inference_mode()
    def generate(self,prompts,queries,seed):
        torch.manual_seed(seed)
        token_lists=self.tok(prompts,add_special_tokens=False)['input_ids']
        limit=CFG['max_context']-CFG['max_new']
        actual=[ids if len(ids)<=limit else ids[:limit//2]+ids[-(limit-limit//2):] for ids in token_lists]
        enc=self.tok.pad({'input_ids':actual},padding=True,return_tensors='pt').to('cuda')
        width=enc.input_ids.shape[1]
        eos=self.lm.generation_config.eos_token_id
        endings=set(eos if isinstance(eos,list) else [eos])
        cfg=GenerationConfig(do_sample=True,temperature=.7,top_p=.8,top_k=20,repetition_penalty=1.05,max_new_tokens=CFG['max_new'],
                             eos_token_id=eos,pad_token_id=self.tok.pad_token_id,use_cache=True)
        output=self.lm.generate(**enc,generation_config=cfg,logits_to_keep=1,
                    stopping_criteria=StoppingCriteriaList([EndQuery(self.tok,width)]) if queries else None)
        result=[]
        for row,ids in zip(output[:,width:].tolist(),token_lists):
            end=next((i for i,t in enumerate(row) if t in endings or t==self.tok.pad_token_id),len(row))
            text=self.tok.decode(row[:end],skip_special_tokens=True)
            reason='eos' if end<len(row) else 'length'
            if queries and EQ in text:
                text=text.split(EQ,1)[0]+EQ
                reason='query_end'
            result.append(dict(text=text,finish_reason=reason,input_tokens=len(ids),input_truncated=len(ids)>limit,output_tokens=end))
        return result
    @torch.inference_mode()
    def retrieve(self,query,data):
        enc=self.et(['query: '+query],return_tensors='pt',truncation=True,max_length=512).to('cuda')
        hidden=self.e5(**enc).last_hidden_state
        mask=enc.attention_mask.unsqueeze(-1).to(hidden.dtype)
        emb=torch.nn.functional.normalize(((hidden*mask).sum(1)/mask.sum(1)).float(),dim=1).cpu().numpy()[0]
        ranked=np.argsort(-(data.vec@emb),kind='stable')[:CFG['retrieval_top_k']]
        return [dict(node_id=int(i),text=data.corpus[i][:CFG['doc_chars']]) for i in ranked]
class Dataset:
    def __init__(self,name):
        self.name=name
        self.classes=read(G/'datasets/common'/name/'label_names.json')
        split=read(G/'data/new-splits'/f'{name}.json')
        self.ids=split['test_ids']
        self.train=split['train_ids']
        assert split['seed']==43 and len(set(self.ids))==len(self.ids)==5000 and not set(self.ids).intersection(self.train)
        self.corpus=[]
        with (S/'datasets/search_r1'/name/'corpus.jsonl').open() as f:
            for i,line in enumerate(f):
                row=json.loads(line)
                assert int(row['id'])==i
                self.corpus.append(row['contents'])
        self.vec=np.load(S/'vectors'/f'{name}.npy',mmap_mode='r')
        assert len(self.vec)==len(self.corpus)==split['node_count']
        self.gold={}
        for line in (G/'datasets/graph_cot'/name/'data.json').open():
            r=json.loads(line)
            assert r['node_id'] not in self.gold and r['answer'] in self.classes
            self.gold[r['node_id']]=r['answer']
        assert set(self.ids+self.train)==set(self.gold)
    def question(self,i):
        options='\n'.join(f'{k}. {v}' for k,v in enumerate(self.classes))
        return f'Which category best describes the target node? Give its numeric category ID in the final box.\nTarget node text:\n{self.corpus[i][:CFG["node_chars"]]}\nCandidates:\n{options}'
def classify(engine,data,nodes):
    instruction=get_gpqa_search_o1_instruction(CFG['max_search']).replace('web searches','searches of this dataset').replace('web pages','node texts').replace('web search','dataset search')
    states=[]
    for i in nodes:
        prompt=engine.chat(instruction+get_task_instruction_multi_choice(data.question(i)))
        states.append(dict(node_id=i,prompt=prompt,history='',turns=[],queries=[],pred=None,done=False,failure=None))
    for turn in range(1,CFG['max_turns']+1):
        active=[s for s in states if not s['done']]
        if not active:break
        seed=trace_seed(data.name,nodes,'reason',turn)
        gens=engine.generate([s['prompt'] for s in active],True,seed)
        requests=[]
        for s,g in zip(active,gens):
            text=g['text']
            step=dict(generation=g,action=None,seed=seed)
            s['turns'].append(step)
            s['prompt']+=text
            s['history']+=text
            matches=re.findall(re.escape(BQ)+r'(.*?)'+re.escape(EQ),text,re.S)
            query=matches[-1].strip() if matches and text.rstrip().endswith(EQ) else ''
            if query:
                step.update(action='search',query=query)
                if query in s['queries']:observation='You have searched this query. Please refer to previous results.'
                elif len(s['queries'])>=CFG['max_search']:observation='Search limit reached. Answer with available information.'
                else:
                    s['queries'].append(query)
                    docs=engine.retrieve(query,data)
                    step['documents']=docs
                    documents='\n'.join(f'**Document {j+1}:**\n'+x['text'] for j,x in enumerate(docs))
                    reader_body=get_webpage_to_reasonchain_instruction(brief(s['history']),query,documents)
                    requests.append((s,step,engine.chat(reader_body)))
                    continue
                step['observation']=observation
                insert=f'\n\n{BR}{observation}{ER}\n\n'
                s['history']+=insert
                s['prompt']+=insert
            else:
                s['pred']=category(text,data.classes)
                step['action']='finish'
                s['failure']=None if s['pred'] is not None else ('generation_limit' if g['finish_reason']=='length' else 'unparsed_final')
                s['done']=True
        if requests:
            reader_seed=trace_seed(data.name,nodes,'reader',turn)
            readers=engine.generate([r[2] for r in requests],False,reader_seed)
            for (s,step,_),reader in zip(requests,readers):
                observation=info(reader['text'])
                step.update(reader=reader,reader_seed=reader_seed,observation=observation)
                insert=f'\n\n{BR}{observation}{ER}\n\n'
                s['prompt']+=insert
                s['history']+=insert
    records=[]
    for s in states:
        i=s['node_id']
        records.append(dict(dataset=data.name,node_id=i,gold=data.gold[i],pred=s['pred'],correct=s['pred']==data.gold[i],
             raw=s['history'],turns=s['turns'],steps=len(s['turns']),searches=len(s['queries']),
             finish_reason=s['turns'][-1]['generation']['finish_reason'],failure=s['failure'] if s['done'] else 'turn_limit'))
    return records
def main():
    shard=int(sys.argv[1])
    assert shard in (0,1)
    dest=ROOT/f'worker{shard}'
    dest.mkdir(exist_ok=True)
    with (dest/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=dict(CFG,shard=shard,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        if (dest/'config.json').exists():assert read(dest/'config.json')==config
        dump(dest/'config.json',config)
        torch.set_num_threads(3)
        engine=Engine()
        assert engine.chat('test').strip().endswith('</think>')
        for name in NAMES:
            data=Dataset(name)
            if name==NAMES[0]:
                smoke=classify(engine,data,[data.train[shard]])
                dump(dest/'train_smoke.json',smoke)
                print('TRAIN_SMOKE',shard,smoke[0]['pred'],smoke[0]['finish_reason'],flush=True)
                if shard==0:
                    query=data.corpus[data.train[0]][:160]
                    docs=engine.retrieve(query,data)
                    reader=engine.generate([engine.chat(get_webpage_to_reasonchain_instruction(data.question(data.train[0]),query,'\n'.join(d['text'] for d in docs)))],False,43)[0]
                    dump(dest/'reader_component_train.json',dict(query=query,docs=docs,reader=reader,observation=info(reader['text'])))
                    print('READER_COMPONENT',len(docs),reader['finish_reason'],flush=True)
            target=dest/name
            target.mkdir(exist_ok=True)
            ids=data.ids[shard::2]
            for start in range(0,len(ids),CFG['micro_batch']):
                group=ids[start:start+CFG['micro_batch']]
                path=target/f'{start:05}.json'
                if path.exists():
                    assert [r['node_id'] for r in read(path)]==group
                    continue
                recs=classify(engine,data,group)
                dump(path,recs)
                print('TEST_PROGRESS',name,start+len(group),'/',len(ids),flush=True)
if __name__=='__main__':main()
