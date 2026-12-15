import json
import os
import sqlite3
import shutil
import zlib
from pathlib import Path

import sys
CODE = Path(__file__).resolve().parent
G = S = QUAD = CODE.parent
BASE = G / 'runs'
PYTHON = Path(sys.executable)
NAMES = ('amazon-computers','amazon-photo','ogbn-products','ogbn-arxiv','pubmed')
METHODS = ('graph-counselor','hipporag2','routerag','trn-final')

def read(path):
    return json.loads(path.read_text())

def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False))
    os.replace(tmp,path)

def splits(name):
    s = read(G/'data/new-splits'/f'{name}.json')
    train, test = s['train_ids'], s['test_ids']
    assert s['seed']==43 and len(set(test))==len(test)==5000
    assert len(set(train))==len(train) and not set(train).intersection(test)
    return train,test,s['node_count']

def corpus(name):
    return S/'datasets/search_r1'/name/'corpus.jsonl'

def classes(name):
    return read(G/'datasets/common'/name/'label_names.json')

def records(name):
    with (G/'datasets/graph_cot'/name/'data.json').open() as f:
        for line in f:
            yield json.loads(line)

def space():
    if shutil.disk_usage(BASE).free < 4 * 1024**3:
        raise RuntimeError('Less than 4 GiB available on experiment volume')

class Store:
    def __init__(self, work):
        self.conn = sqlite3.connect(work/'records.sqlite')
        self.conn.execute('CREATE TABLE IF NOT EXISTS records (dataset TEXT, node INTEGER, part TEXT, payload BLOB, PRIMARY KEY(dataset,node,part))')
        self.conn.commit()
    def ids(self,name,part):
        return {r[0] for r in self.conn.execute('SELECT node FROM records WHERE dataset=? AND part=?',(name,part))}
    def put(self,name,node,part,data):
        entry=zlib.compress(json.dumps(data,ensure_ascii=False).encode(),3)
        with self.conn:
            self.conn.execute('INSERT INTO records VALUES(?,?,?,?)',(name,node,part,entry))
    def rows(self,name,part):
        for node,payload in self.conn.execute('SELECT node,payload FROM records WHERE dataset=? AND part=? ORDER BY node',(name,part)):
            yield node,json.loads(zlib.decompress(payload))

def score_dataset(store,work,name,test):
    import gzip
    gold={r['node_id']:r['answer'] for r in records(name) if r['split']=='test'}
    assert set(gold)==set(test)==store.ids(name,'test') and len(test)==5000
    correct=missing=0
    tmp=work/(name+'.predictions.jsonl.gz.tmp')
    with gzip.open(tmp,'wt',encoding='utf8',compresslevel=3) as f:
        for node,row in store.rows(name,'test'):
            pred=row['pred']
            ok=pred==gold[node]
            correct+=int(ok)
            missing+=int(pred is None)
            print(json.dumps(dict(dataset=name,node_id=node,gold=gold[node],pred=pred,correct=ok,raw=row),
                             ensure_ascii=False),file=f)
    tmp.replace(work/(name+'.predictions.jsonl.gz'))
    return dict(correct=correct,total=len(test),accuracy=correct/len(test),missing=missing)

def finish_scores(work,scores):
    assert set(scores)==set(NAMES)
    correct=sum(v['correct'] for v in scores.values())
    total=sum(v['total'] for v in scores.values())
    write(work/'result.json',dict(stage='evaluation',datasets=scores,correct=correct,total=total,accuracy=correct/total))
