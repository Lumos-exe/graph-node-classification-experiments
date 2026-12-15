from pathlib import Path
import re
import json
import torch
import numpy as np
from counselor_actions import get_action_list
from transformers import AutoModel,AutoTokenizer
from common import score_dataset,finish_scores,BASE,G,S,QUAD,NAMES,Store,classes,read,records,space,splits,write

SCHEMA='Every node has a numeric ID, a text feature, and connected neighbors. Feature accepts text and Neighbor or Degree accepts connected. The label is to be inferred.'
ASSETS=read(Path(__file__).resolve().parent/'prompts.json')

class Tools:
    def __init__(self):
        self.tok=AutoTokenizer.from_pretrained(S/'models/e5-base-v2',local_files_only=True)
        self.enc=AutoModel.from_pretrained(S/'models/e5-base-v2',local_files_only=True).eval() # CPU
    def load(self,name):
        self.graph=read(G/'datasets/graph_cot'/name/'graph.json')
        if G==QUAD:
            import faiss
            faiss.omp_set_num_threads(1)
            self.index=faiss.read_index(str(S/'datasets/search_r1'/name/'e5_Flat.index'))
            assert self.index.ntotal==len(self.graph)
        else:
            self.vec=np.load(S/'vectors'/f'{name}.npy',mmap_mode='r')
            assert len(self.vec)==len(self.graph)
    @torch.inference_mode()
    def retrieve(self,keyword):
        x=self.tok('query: '+keyword,return_tensors='pt',max_length=512,truncation=True)
        mask=x.attention_mask.unsqueeze(-1)
        v=torch.nn.functional.normalize((self.enc(**x).last_hidden_state*mask).sum(1)/mask.sum(1),dim=1).numpy()
        return str(int(self.index.search(v,1)[1][0,0] if G==QUAD else (self.vec @ v[0]).argmax()))
    def execute(self,action):
        outputs=[]
        mid=[]
        for op in get_action_list(action):
            if re.search(r'\[mid,',op,re.I):
                inputs=[re.sub(r'\[mid,','['+node+',',op,flags=re.I) for node in mid]
            else:inputs=[op]
            for command in inputs:
                obs,answer=self.single(command)
                outputs.append(obs)
                if answer is not None:return ' '.join(outputs),answer
                if command.lower().startswith('retrieve[') and obs.isdigit():mid=[obs]
                if command.lower().startswith('neighbor[') and obs.startswith('['):mid=[str(n) for n in json.loads(obs)]
        return ' '.join(outputs) or 'Invalid action syntax.',None

    def single(self,action):
        s=action.strip().strip('`')
        match=re.fullmatch(r'(Retrieve|Feature|Neighbor|Degree|Finish)\[(.*)\][.!]?',s,re.I)
        if not match:return 'Invalid action syntax.',None
        op,arg=match[1].lower(),match[2].strip()
        clean=lambda x:x.strip().strip('"\'')
        if op=='finish':return 'Finished.',clean(arg)
        if op=='retrieve':return self.retrieve(clean(arg)),None
        if ',' not in arg:return 'Expected a node ID and an attribute or edge type.',None
        node,attr=map(clean,arg.rsplit(',',1))
        nested=re.fullmatch(r'Retrieve\[(.*)\]',node,re.I)
        if nested:node=self.retrieve(clean(nested[1]))
        if node not in self.graph:return 'Unknown node ID.',None
        record=self.graph[node]
        if op=='feature' and attr=='text':return record['features']['text'],None
        if op in ('degree','neighbor') and attr=='connected':
            links=record['neighbors']['connected']
            return (str(len(links)) if op=='degree' else str(links)),None
        return 'Unknown attribute or edge type.',None

def solve(model,tools,name,node,options):
    ref='amazon' if name.startswith('amazon') or name=='ogbn-products' else 'dblp'
    question=f'Which category best describes node {node}? Choose exactly one of {json.dumps(options)}. Use Finish[category name].'
    trace=[]
    def role(label,template,example,scratch,reflection='',one_line=False):
        prompt=ASSETS[template].format(examples=ASSETS[example][ref],graph_definition=SCHEMA,
                              question=question,scratchpad=scratch,reflections=reflection)
        res=model.generate([{'role':'system','content':'You are a helpful AI bot.'},{'role':'user','content':prompt}],
                           .3 if label=='judge' else .7,one_line)
        trace.append(dict(role=label,**res))
        return res['raw'].strip()
    reflection=''
    first=None
    for trial in range(3):
        scratch=''
        pred=None
        failure='step_limit'
        for step in range(1,11):
            for label in ('Plan','Thought','Action'):
                scratch+=f'\n{label} {step}: '
                output=role(label,'REFLECT_PLAN_GraphAgent_NEW_INSTRUCTION','PLAN_EXAMPLES',scratch,reflection,True)
                line=output.splitlines()[0] if output else ''
                line=re.sub(rf'^{label}(?:\s+\d+)?\s*:\s*','',line,flags=re.I)
                scratch+=line
            obs,ans=tools.execute(line)
            trace.append(dict(trial=trial+1,step=step,action=line,observation=obs))
            scratch+='\nObservation '+str(step)+': '+obs
            if ans is not None:
                pred=next((c for c in options if c.casefold()==ans.casefold()),None)
                failure=None if pred is not None else 'invalid_category'
                break
        if trial==0:first=pred
        if pred is not None:
            judgment=role('judge','EVAL_COMPOUND_PLAN_Agent_INSTRUCTION','PLAN_SHORT_EVAL_EXAMPLES',scratch)
            verdicts=re.findall(r'\[(yes|no)\]',judgment,re.I)
            if verdicts and verdicts[-1].lower()=='yes':break
        if trial<2:
            reflection=role('reflection','COUMPOUND_REFLECT_Agent_INSTRUCTION','PLAN_SHORT_REFLECT_EXAMPLES',scratch)
    return dict(pred=pred,first=first,trace=trace,failure=failure,interactions=sum('observation' in x for x in trace),total_tokens=sum(x.get('output_tokens',0) for x in trace))

def run(model,work):
    tools=Tools()
    store=Store(work)
    scores={}
    for name in NAMES:
        space()
        tools.load(name)
        train,test,_=splits(name)
        options=classes(name)
        for part,nodes in [('train_smoke',train[:1]),('test',test)]:
            done=store.ids(name,part)
            for count,node in enumerate(nodes):
                if node in done:continue
                if count%10==0:space()
                torch.manual_seed(43+node)
                value=solve(model,tools,name,node,options)
                store.put(name,node,part,value)
                if part=='train_smoke' and not any(x.get('action') and x.get('observation') not in ('Invalid action syntax.','Unknown node ID.') for x in value['trace']):
                    raise RuntimeError(f'{name}: train pilot did not execute a valid graph action')
                if count%5==0:write(work/'progress.json',dict(dataset=name,part=part,count=count+1))
        scores[name]=score_dataset(store,work,name,test)
        del tools.graph
    finish_scores(work,scores)
