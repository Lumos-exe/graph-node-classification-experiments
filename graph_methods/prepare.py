from pathlib import Path
import json
import sys
import importlib.util
from common import BASE,G,S,QUAD,NAMES,classes,corpus,read,records,splits,write

def prepare():
    for mod in ('torch','transformers','numpy','pyarrow'):
        assert importlib.util.find_spec(mod), mod
    for model in ('Qwen3.5-4B','e5-base-v2'):
        assert (S/'models'/model/'config.json').is_file(),model
    import pyarrow as pa
    import pyarrow.parquet as pq
    train_rows=[]
    manifest={}
    directory=BASE/'inputs'
    directory.mkdir(parents=True,exist_ok=True)
    for name in NAMES:
        train,test,total=splits(name)
        options=classes(name)
        labels={r['node_id']:r['answer'] for r in records(name) if r['split']=='train'}
        assert set(labels)==set(train) and set(labels.values())<=set(options)
        assert (G/'datasets/graph_cot'/name/'graph.json').is_file()
        vector=S/'datasets/search_r1'/name/'e5_Flat.index' if G==QUAD else S/'vectors'/f'{name}.npy'
        assert vector.is_file()
        n=0
        with corpus(name).open() as f:
            for n,line in enumerate(f,1):
                r=json.loads(line)
                node=int(r['id'])
                assert node==n-1 and isinstance(r['contents'],str)
                if node in labels:
                    prompt=('Classify node '+str(node)+'. Node text: '+r['contents']+'\nCandidates: '+json.dumps(options)+
                            '\nUse <think> for reasoning. You may retrieve with <search>[passage] query</search>, '
                            '<search>[graph] query</search>, or both routes. Give one category in <answer>...</answer>.')
                    train_rows.append(dict(data_source=name,prompt=[dict(role='user',content=prompt)],ability='node_classification',
                                           reward_model=dict(style='rule',ground_truth=dict(target=[labels[node]])),
                                           extra_info=dict(dataset=name,index=node,split='train')))
        assert n==total
        manifest[name]=dict(n_train=len(train),n_test=len(test),n_corpus=total)
    assert len(train_rows)==3785
    pq.write_table(pa.Table.from_pylist(train_rows),directory/'route_train.tmp')
    (directory/'route_train.tmp').replace(directory/'route_train.parquet')
    write(BASE/'ready.json',dict(methods=['graph-counselor','hipporag2','routerag'],datasets=manifest,
                                revisions=read(Path(__file__).resolve().parent/'assets.json')['revisions'],seed=43,thinking=False,max_new_tokens=2048))

if __name__=='__main__':prepare()
