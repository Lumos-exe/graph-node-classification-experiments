import re
import json
import torch
import numpy as np
from counselor_actions import get_action_list
from transformers import AutoModel,AutoTokenizer
from common import score_dataset,finish_scores,BASE,G,S,QUAD,NAMES,Store,classes,read,records,space,splits,write

from agent import solve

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
        self.read_ids=[]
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
        if op=='feature' and attr=='text':
            self.read_ids.append(node)
            return record['features']['text'],None
        if op in ('degree','neighbor') and attr=='connected':
            links=record['neighbors']['connected']
            return (str(len(links)) if op=='degree' else str(links)),None
        return 'Unknown attribute or edge type.',None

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
