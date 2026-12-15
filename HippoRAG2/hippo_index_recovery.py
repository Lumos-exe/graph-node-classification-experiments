"""Only rebuild missing graph state for a matching, interrupted native index."""
import hashlib
from pathlib import Path
from common import read

def index_hippo(graph,work,documents):
    if (work/'indexed.json').exists():
        raise RuntimeError('Refusing to rebuild a completed index')
    if graph._graph_state_available or not graph.chunk_embedding_store.get_all_ids():
        return graph.index(documents)
    # A missing graph and a complete chunk table is an interrupted first build.
    # HippoRAG validates its manifest and embeddings during construction and
    # checks OpenIE provenance on index(). Keep all of those checks enabled.
    cfg=graph.global_config
    if cfg.force_openie_from_scratch or cfg.force_index_from_scratch or Path(graph._graph_pickle_filename).exists():
        raise RuntimeError('Unexpected existing graph or forced re-extraction')
    expected=['chunk-'+hashlib.md5(doc.encode()).hexdigest() for doc in documents]
    store=graph.chunk_embedding_store
    if store.get_all_ids()!=expected or any(store.get_hash_id(doc)!=key for doc,key in zip(documents,expected)):
        raise RuntimeError('Stored chunk hashes or order differ from the current corpus')
    saved=Path(graph.openie_state_path)
    if not saved.exists():saved=Path(graph.openie_results_path)
    cache=read(work/'openie_cache.json')['docs']
    if (len(cache)!=len(documents) or any(r['passage']!=doc for r,doc in zip(cache,documents))
            or cache!=read(saved)['docs']):
        raise RuntimeError('OpenIE state differs from the local extraction cache')
    del cache,expected
    print('HIPPO_GRAPH_RECOVERY verified',len(documents),'chunks and OpenIE rows, rebuilding missing graph',flush=True)
    cfg.force_index_from_scratch=True
    try:
        return graph.index(documents)
    finally:
        cfg.force_index_from_scratch=False

def completed_score(store,work,name,train_ids,test):
    """Check and reuse already scored results without loading a completed graph."""
    import gzip,json
    from common import records
    path=work/(name+'.predictions.jsonl.gz')
    if not path.is_file():return None
    if store.ids(name,'train_smoke')!=set(train_ids[:1]):return None
    gold={r['node_id']:r['answer'] for r in records(name) if r['split']=='test'}
    assert len(test)==len(gold)==5000 and set(gold)==set(test)==store.ids(name,'test')
    correct=missing=0
    with gzip.open(path,'rt') as f:
        for line,(node,row) in zip(f,store.rows(name,'test'),strict=True):
            ok=row['pred']==gold[node]
            assert json.loads(line)==dict(dataset=name,node_id=node,gold=gold[node],pred=row['pred'],correct=ok,raw=row)
            correct+=int(ok)
            missing+=int(row['pred'] is None)
    return dict(correct=correct,total=len(test),accuracy=correct/len(test),missing=missing)
