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
    if shutil.disk_usage(WORK).free < 4 * 1024**3:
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


WORK = Path(os.getenv('ROUTERAG_RUN_DIR') or BASE / 'routerag').resolve()
REUSE = bool(os.getenv('ROUTERAG_INDEX_ROOT'))
INDEX = Path(os.getenv('ROUTERAG_INDEX_ROOT') or WORK).resolve()


def generation_batch():
    value = int(os.getenv('ROUTERAG_GENERATION_BATCH', '5'))
    if not 1 <= value <= 5:
        raise ValueError('ROUTERAG_GENERATION_BATCH must be between 1 and 5')
    return value


def check_run():
    if REUSE and (WORK == INDEX or INDEX in WORK.parents or WORK in INDEX.parents):
        raise ValueError('Choose a separate ROUTERAG_RUN_DIR outside the existing index tree')
    marker = WORK / 'protocol.json'
    config = dict(objective="grpo-masked-entropy-warmup",interactions=4, last_turn=True, eval='deepqa', seed=43,
                  generation_batch=generation_batch(), index=str(INDEX))
    if marker.exists():
        if read(marker) != config:
            raise ValueError('Run configuration changed. Choose a new ROUTERAG_RUN_DIR.')
    else:
        if any((WORK / item).exists() for item in ('training.pt','training_config.json',
                                                   'records.sqlite','final-adapter','result.json')):
            raise ValueError('Existing run without matching protocol. Choose a new ROUTERAG_RUN_DIR.')
        WORK.mkdir(parents=True, exist_ok=True)
        write(marker, config)


def verify_index(name, total):
    import pyarrow.parquet as pq
    root = INDEX / name
    db = root / 'Qwen3.5-4B_e5-base-v2'
    if read(root / 'indexed.json')['documents'] != total:
        raise ValueError(f'{name}: index size mismatch')
    required = [root / 'openie_results_ner_Qwen3.5-4B.json']
    vectors = [db / 'entity_embeddings/vdb_entity.parquet']
    if name == 'ogbn-arxiv' and (root / 'compact-enabled.json').is_file():
        required.extend(db / 'compact-v1' / f for f in ('complete.json','pairs','weights'))
        blocks = sorted((db / 'fact_embeddings/checked-blocks-v1').glob('part-*.parquet'))
        if not blocks:
            raise FileNotFoundError('Missing arXiv fact blocks')
        vectors.extend(blocks)
    else:
        required.append(db / 'graph.pickle')
        vectors.append(db / 'fact_embeddings/vdb_fact.parquet')
    for file in required:
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(file)
    for file in vectors:
        if not pq.read_metadata(file).num_rows:
            raise ValueError(f'Empty index file {file}')
    with corpus(name).open() as stream:
        expected = {f"Node {r['id']}\n{r['contents']}" for r in map(json.loads, stream)}
    with pq.ParquetFile(db / 'chunk_embeddings/vdb_chunk.parquet') as chunks:
        if chunks.metadata.num_rows != total:
            raise ValueError(f'{name}: wrong chunk count')
        for batch in chunks.iter_batches(columns=['content'], batch_size=2048):
            for text in batch.column(0).to_pylist():
                if text not in expected:
                    raise ValueError(f'{name}: mismatched or duplicate document')
                expected.remove(text)
    if expected:
        raise ValueError(f'{name}: missing documents')
