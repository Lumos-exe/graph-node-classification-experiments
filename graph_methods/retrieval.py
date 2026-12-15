import json
import re
import sys
from collections import OrderedDict
from common import score_dataset,finish_scores,BASE,NAMES,Store,classes,corpus,read,records,space,splits,write
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'native'))
import adapters

def open_graph(method,work,llm,encoder,documents):
    space()
    common=dict(save_dir=str(work),llm_model_name='Qwen3.5-4B',embedding_model_name='e5-base-v2')
    if method=='hipporag2':
        from hipporag import HippoRAG
        from hipporag.utils.config_utils import BaseConfig
        cfg=BaseConfig(seed=43,openie_ner_max_tokens=2048,openie_triple_max_tokens=2048,max_new_tokens=2048)
        cfg.llm_base_url='local://qwen35-off2048'
        if work.name=='ogbn-arxiv' and (work/'knn-resume.json').is_file():
            if (work/'edge-resume.json').exists():
                from hippo_compact import CompactHippo as HippoRAG
            else:
                from hippo_arxiv import ArxivHippo as HippoRAG
        graph=HippoRAG(global_config=cfg,**common,extraction_llm=llm,qa_llm=llm,embedding_model=encoder,
                       index_identity='Qwen3.5-4B-off2048+e5-base-v2-v1')
        path=work/'openie_results_ner_Qwen3.5-4B.json'
        # Both phases use the same local provider, prompts, fixed weight and cache hashes.
        if not path.exists():
            cache=read(work/'openie_cache.json')
            assert [d['passage'] for d in cache['docs']]==documents
            cache['provenance']=graph._current_openie_provenance()
            write(path,cache)
            del cache
    else:
        import shutil
        path=work/'openie_results_ner_Qwen3.5-4B.json'
        if not path.exists():
            temp=path.with_suffix('.partial')
            shutil.copyfile(work/'openie_cache.json',temp)
            temp.replace(path)
        import routerag
        from routerag.utils.config_utils import BaseConfig
        adapters.current_llm,adapters.current_encoder=llm,encoder
        cfg=BaseConfig(enable_vllm=False)
        factory=routerag.RouteRAG
        if work.name=='ogbn-arxiv' and (work/'compact-enabled.json').exists():
            from route_memory import Route
            factory=Route
        graph=factory(global_config=cfg,reader_name='Qwen3.5-4B',**common)
    if not (work/'indexed.json').exists():
        if method=='hipporag2':
            from hippo_index_recovery import index_hippo
            index_hippo(graph,work,documents)
        else:
            graph.index(documents)
        write(work/'indexed.json',dict(documents=len(documents)))
    graph.prepare_retrieval_objects()
    return graph

def parse_answer(raw,options):
    answers=re.findall(r'<answer>\s*(.*?)\s*</answer>',raw,re.I|re.S)
    if not answers:return None
    return next((c for c in options if c.casefold()==answers[-1].strip().casefold()),None)

def target(text,options):
    return 'Classify the following target.\n'+text+'\nCandidate categories: '+json.dumps(options)+'\nReturn one exact category inside <answer>...</answer>.'

def finish(model,work,method):
    llm=adapters.LocalLLM(model)
    encoder=adapters.E5()
    store=Store(work)
    cache=OrderedDict()
    def dataset(name):
        if name not in cache:
            cache.clear()
            if method=='routerag':
                import gc
                gc.collect()
            docs=[]
            with corpus(name).open() as f:
                for line in f:
                    r=json.loads(line)
                    docs.append(f"Node {r['id']}\n{r['contents']}")
            graph=open_graph(method,work/name,llm,encoder,docs)
            cache[name]=(graph,docs,classes(name))
        return cache[name]
    if method=='routerag':
        from route_policy import train,rollout
        train(model,work,dataset)
    scores={}
    for name in NAMES:
        train_ids,test,_=splits(name)
        if method=='hipporag2':
            from hippo_index_recovery import completed_score
            previous=completed_score(store,work,name,train_ids,test)
            if previous is not None:
                scores[name]=previous
                print('HIPPO_REUSE',name,previous['total'],flush=True)
                continue
            print('HIPPO_LOAD',name,flush=True)
        graph,docs,opts=dataset(name)
        for part,ids in [('train_smoke',train_ids[:1]),('test',test)]:
            done=store.ids(name,part)
            for j,node in enumerate(ids):
                if node in done:continue
                if j%16==0:space()
                question=target(docs[node],opts)
                llm.calls.clear()
                if method=='hipporag2':
                    result=graph.retrieve([question],num_to_retrieve=5)[0]
                    messages=[dict(role='user',content='Use these retrieved passages to answer.\n'+'\n\n'.join(result.docs)+'\n\n'+question)]
                    raw=model.generate(messages)
                    pred=parse_answer(raw['raw'],opts)
                    row=dict(pred=pred,failure=None if pred is not None else 'missing_or_invalid_answer',interactions=1,reader=raw,question=question,docs=result.docs,filter=llm.calls.copy(),
                             total_tokens=sum(r['output_tokens'] for r in llm.calls)+raw['output_tokens'])
                else:
                    row=rollout(model,graph,question,opts,sampling=False)
                store.put(name,node,part,row)
                if j%5==0:write(work/'progress.json',dict(stage='evaluation',dataset=name,part=part,count=j+1))
        scores[name]=score_dataset(store,work,name,test)
        del graph,docs
    finish_scores(work,scores)
