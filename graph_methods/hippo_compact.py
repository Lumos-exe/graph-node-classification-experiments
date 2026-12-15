"""Immutable weighted graph for arXiv retrieval, assembled from verified native contributions."""
import gc,hashlib,time
from pathlib import Path
import numpy as np
import igraph as ig
from common import read,write
from hippo_arxiv import ArxivHippo
from hippo_edges import vec_hash,version,guard,save_array,digest

def merge(keys,weights):
    """Combine reverse edges using max, retaining the first insertion order."""
    if len(keys)==0:return keys,weights
    order=np.argsort(keys,kind='stable')
    sorted_keys=keys[order]
    first=np.flatnonzero(np.r_[True,sorted_keys[1:]!=sorted_keys[:-1]])
    del sorted_keys
    at=order[first]
    vals=np.maximum.reduceat(weights[order],first)
    del order,first
    keep=np.zeros(len(keys),dtype=bool)
    keep[at]=True
    weights[at]=vals
    del at,vals
    return keys[keep],weights[keep]

def stamp(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

class CompactHippo(ArxivHippo):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        assert not self.graph.is_directed() and not self._graph_state_available
        self.area=Path(self.working_dir)/'edge-blocks-v2'
        self.ready=read(self.area/'ready.json')
        self.out=Path(self.working_dir)/'weighted-v2'
        self.out.mkdir(exist_ok=True)
        self.names=self.entity_embedding_store.hash_ids+self.chunk_embedding_store.hash_ids
        self.node_order=vec_hash(self.names)
        self._check_sources()
        self.fingerprint=dict(order=self.node_order,blocks=stamp(self.area/'ready.json'),
                              manifest=stamp(Path(self.working_dir)/'index_manifest.json'),
                              extraction=stamp(self.openie_state_path),format=2)
        if (self.out/'complete.json').exists():
            self.restore()
    def _check_sources(self):
        cfg=self.global_config
        meta=self.ready['meta']
        conf=meta['config']
        assert not cfg.force_openie_from_scratch and not cfg.force_index_from_scratch
        assert (cfg.synonymy_edge_topk,cfg.synonymy_edge_sim_threshold,cfg.synonymy_edge_query_batch_size,
                cfg.synonymy_edge_key_batch_size)==(conf['k'],conf['threshold'],conf['query'],conf['key'])
        assert meta['schema']==2 and meta['n']==len(self.entity_embedding_store.hash_ids)
        assert meta['order']==vec_hash(self.entity_embedding_store.hash_ids)
        src=Path(self.working_dir)/'knn-blocks-v1'
        assert conf==read(src/'settings.json')
        blocks=self.ready['pieces']
        assert len(blocks)==(meta['n']+conf['query']-1)//conf['query']
        for j,row in enumerate(blocks):
            assert row['source']==version(src/f"{j*conf['query']:08d}.npz")
    def index(self,docs):
        if self._graph_state_available:
            assert docs==self.chunk_embedding_store.texts
            return
        return super().index(docs)
    def add_synonymy_edges(self,query_node_keys=None):
        # Synonym contributions are already ordered by source row and native rank.
        assert query_node_keys is None and getattr(self,'_pending_synonymy_entity_ids',None) is None
        assert not self._graph_state_available and self.graph.ecount()==0
    def augment_graph(self):
        """Only build from an empty graph. No incremental insertions or deletions."""
        assert not self.graph.is_directed() and not self.graph.vcount()
        rr=self.ready['pieces']
        cap=len(self.node_to_node_stats)+sum(r['count'] for r in rr)
        print('EDGE_ASSEMBLY',cap,guard(),flush=True)
        keys=np.empty(cap,dtype=np.uint64)
        weights=np.empty(cap,dtype=np.float64)
        index={s:i for i,s in enumerate(self.names)}
        assert len(index)==len(self.names)<2**32
        used=0
        # Native fact edges have a count per source chunk. Passage edges weigh 1.
        for edge,w in self.node_to_node_stats.items():
            a,b=edge
            if a==b or a not in index or b not in index:continue
            count=sum(self._fact_edge_source_counts.get(edge,{}).values())
            base=max(count,int(edge in self._passage_edge_sources))
            assert base==w and base>0
            i,j=index[a],index[b]
            keys[used]=(min(i,j)<<32)|max(i,j)
            weights[used]=base
            used+=1
        del index
        self._fact_edge_source_counts={}
        self._passage_edge_sources={}
        self.node_to_node_stats={}
        self._synonym_edge_scores={}
        gc.collect()
        block=self.ready['meta']['config']['query']
        for pos,record in enumerate(rr):
            if pos%100==0:guard()
            x=np.load(self.area/f'{pos*block:08d}.npy',allow_pickle=False)
            assert x.shape==(record['count'],3) and x.dtype==np.uint32 and digest(x.ravel())==record['sha']
            i,j=x[:,:2].T
            stop=used+len(x)
            keys[used:stop]=(np.minimum(i,j).astype(np.uint64)<<32)|np.maximum(i,j)
            weights[used:stop]=x[:,2].copy().view(np.float32)
            used=stop
        print('EDGE_MERGE',used,guard(),flush=True)
        codes,w=merge(keys[:used],weights[:used])
        del keys,weights
        print('EDGE_PERSIST',len(codes),guard(),flush=True)
        for f,x in [('codes.npy',codes),('weights.npy',w)]:
            save_array(self.out/f,x)
        info=dict(fingerprint=self.fingerprint,nodes=len(self.names),edges=len(codes),codes=digest(codes),weights=digest(w))
        write(self.out/'complete.json',info)
        del x,codes,w
        self.restore()
    def restore(self):
        info=read(self.out/'complete.json')
        assert info['fingerprint']==self.fingerprint and info['nodes']==len(self.names)
        codes,w=[np.load(self.out/f,mmap_mode='r',allow_pickle=False) for f in ('codes.npy','weights.npy')]
        assert len(codes)==len(w)==info['edges'] and digest(codes)==info['codes'] and digest(w)==info['weights']
        pairs=np.empty((len(codes),2),dtype=np.int64)
        pairs[:,0]=codes>>32
        pairs[:,1]=codes&0xffffffff
        assert (pairs[:,0]<pairs[:,1]).all() and (pairs[:,1]<len(self.names)).all()
        assert np.isfinite(w).all() and (w>0).all()
        print('EDGE_GRAPH',len(codes),guard(),flush=True)
        self.graph=ig.Graph(n=len(self.names),edges=pairs,directed=False)
        del pairs
        self.graph.vs['name']=self.names
        self.graph.es['weight']=w.tolist()
        assert self.graph.ecount()==info['edges']
        self._graph_state_available=True
        self._graph_edge_schema_available=False
        print('EDGE_READY',len(codes),guard(),flush=True)
    def save_igraph(self):
        assert self._graph_state_available and (self.out/'complete.json').is_file()
    def delete(self,*args,**kwargs):
        raise RuntimeError('Frozen evaluation graph')
