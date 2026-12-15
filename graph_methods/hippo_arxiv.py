"""Resume a frozen arXiv index. Keep the native query and key batches and top-k order."""
import gc,hashlib,importlib,os,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pyarrow.parquet as pq
import torch
from common import read,write,space
from hipporag.embedding_store import EmbeddingStore,compute_mdhash_id
native=importlib.import_module('hipporag.HippoRAG')

def available():
    return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/1024**2

def room():
    space()
    if available()<7:raise RuntimeError('Host memory low, preserve committed HippoRAG2 blocks')

class ExistingStore(EmbeddingStore):
    """Validated, immutable parquet tables. Materialize vectors only when requested."""
    def _load_data(self):
        room()
        self.hash_ids,self.texts=[],[]
        self.embeddings=None
        self.hash_id_to_idx={}
        self.text_to_hash_id={}
        self.hash_id_to_row={}
        with pq.ParquetFile(self.filename) as reader:
            for b in reader.iter_batches(batch_size=8192,columns=['hash_id','content'],use_threads=False):
                for h,t in zip(b.column('hash_id').to_pylist(),b.column('content').to_pylist(),strict=True):
                    assert h==compute_mdhash_id(t,self.namespace+'-') and h not in self.hash_id_to_idx
                    self.hash_id_to_idx[h]=len(self.hash_ids)
                    self.text_to_hash_id[t]=h
                    self.hash_ids.append(h)
                    self.texts.append(t)
                    self.hash_id_to_row[h]=dict(hash_id=h,content=t)
            assert len(self.hash_ids)==reader.metadata.num_rows>0
        print('HIPPO_TABLE',self.namespace,len(self.hash_ids),flush=True)
    def insert_strings(self,texts):
        # This optimization is only for complete, previously saved tables.
        assert len(set(texts))==len(self.hash_ids) and all(t in self.text_to_hash_id for t in texts),self.namespace
    def get_embeddings(self,hash_ids,dtype=np.float32):
        if not hash_ids:return []
        if self.embeddings is None:
            room()
            pos=0
            with pq.ParquetFile(self.filename) as reader:
                for b in reader.iter_batches(batch_size=8192,columns=['hash_id','embedding'],use_threads=False):
                    end=pos+b.num_rows
                    assert b.column('hash_id').to_pylist()==self.hash_ids[pos:end]
                    c=b.column('embedding')
                    assert not c.null_count and not c.flatten().null_count
                    v=c.flatten().to_numpy().reshape(b.num_rows,-1)
                    assert v.dtype==np.float32 and np.isfinite(v).all() and (c.value_lengths().to_numpy()==v.shape[1]).all()
                    if not pos:arr=np.empty((len(self.hash_ids),v.shape[1]),dtype=np.float32)
                    arr[pos:end]=v
                    pos=end
            assert pos==len(self.hash_ids)
            self.embeddings=arr
        if hash_ids==self.hash_ids:return np.asarray(self.embeddings,dtype=dtype)
        return self.embeddings[[self.hash_id_to_idx[h] for h in hash_ids]].astype(dtype,copy=False)
    def get_embedding(self,hash_id,dtype=np.float32):
        return self.get_embeddings([hash_id],dtype)[0].copy()

class Results:
    """Read one checkpoint at a time in native key order."""
    def __init__(self,root,keys,qn):
        self.root,self.ids,self.qn=root,keys,qn
        self.start=-1
        self.pos=0
    def keys(self):return self.ids
    def __len__(self):return len(self.ids)
    def __getitem__(self,key):
        # Native add_synonymy_edges visits a monotone subsequence of keys.
        i=self.ids.index(key,self.pos)
        self.pos=i+1
        start=i//self.qn*self.qn
        if self.start!=start:
            self.offset,self.index,self.score=load_block(self.root,start,min(self.qn,len(self)-start),len(self))
            self.start=start
        a,b=self.offset[i-start:i-start+2]
        return [self.ids[j] for j in self.index[a:b]],self.score[a:b].tolist()

def load_block(root,start,n,total):
    with np.load(root/f'{start:08d}.npz',allow_pickle=False) as saved:
        offsets,ids,scores=saved['offsets'],saved['ids'],saved['scores']
    assert len(offsets)==n+1 and offsets[0]==0 and (np.diff(offsets)>=0).all()
    assert len(ids)==len(scores)==offsets[-1] and (ids>=0).all() and (ids<total).all()
    assert np.isfinite(scores).all()
    return offsets,ids,scores

def one_batch(q,keys,k,kn):
    # Same local top-k, absolute indices, concatenation layout and final top-k.
    m=len(q)
    size=sum(min(k,len(keys)-j,kn) for j in range(0,len(keys),kn))
    values=torch.empty((m,size),device=q.device,dtype=torch.float32)
    indices=torch.empty((m,size),device=q.device,dtype=torch.long)
    left=0
    for off in range(0,len(keys),kn):
        key=keys[off:off+kn].to(q.device)
        scores,ids=torch.topk(torch.mm(q,key.T),min(k,len(key)),dim=1,largest=True,sorted=True)
        right=left+scores.shape[1]
        values[:,left:right]=scores
        indices[:,left:right]=ids.add_(off)
        left=right
        del scores,ids,key
    scores,order=torch.topk(values,min(k,size),dim=1,largest=True,sorted=True)
    return indices.gather(1,order).cpu().numpy(),scores.cpu().numpy()

def knn(query_ids,key_ids,query_vecs,key_vecs,k,query_batch_size,key_batch_size,*,folder,threshold):
    assert query_ids==key_ids and np.array_equal(query_vecs,key_vecs)
    qn,kn=query_batch_size,key_batch_size
    assert key_vecs.dtype==np.float32 and key_vecs.flags.c_contiguous
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    h=hashlib.sha256(memoryview(key_vecs).cast('B'))
    for key in key_ids:h.update(key.encode()+b'\0')
    settings=dict(schema=1,sha=h.hexdigest(),k=k,query=qn,key=kn,threshold=threshold,
                  torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu',
                  precision=torch.get_float32_matmul_precision())
    root=Path(folder)/'knn-blocks-v1'
    root.mkdir(exist_ok=True)
    if (root/'settings.json').exists():assert read(root/'settings.json')==settings
    else:
        assert not any(root.glob('*.npz'))
        write(root/'settings.json',settings)
    total=len(key_ids)
    keys=None
    reused=0
    for start in range(0,total,qn):
        room()
        end=min(start+qn,total)
        dest=root/f'{start:08d}.npz'
        if dest.is_file():
            load_block(root,start,end-start,total)
            reused+=1
            continue
        if keys is None:
            print('HIPPO_KNN',settings,'resuming',start,flush=True)
            keys=torch.nn.functional.normalize(torch.from_numpy(key_vecs),dim=1)
            # Keep a single normalized matrix. A CPU-resident key table is also supported.
            if device.type=='cuda':
                free=torch.cuda.mem_get_info()[0]
                need=keys.numel()*4+qn*((total+kn-1)//kn)*k*12+3*1024**3
                if free>need:keys=keys.to(device)
        ids,scores=one_batch(keys[start:end].clone().to(device),keys,k,kn)
        assert np.isfinite(scores).all() and (scores[:,1:]<=scores[:,:-1]).all()
        # The native loop breaks on the first score below threshold.
        mask=scores.astype(np.float64)>=threshold
        offsets=np.r_[0,np.cumsum(mask.sum(axis=1))]
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as fp:
            np.savez(fp,offsets=offsets,ids=ids[mask].astype(np.int32),scores=scores[mask])
            fp.flush()
            os.fsync(fp.fileno())
        tmp.replace(dest)
        write(root/'progress.json',dict(completed=end,total=total,reused=reused,at=time.time(),available_gib=available()))
        if start==0 or start//qn%25==0 or end==total:print('HIPPO_KNN_COMMIT',end,total,flush=True)
        del ids,scores,mask
    del keys
    if device.type=='cuda':torch.cuda.empty_cache()
    return Results(root,key_ids,qn)

class ArxivHippo(native.HippoRAG):
    def __init__(self,*args,**kwargs):
        def store(encoder,path,batch,ns,cfg):
            assert cfg.vector_store_type=='parquet'
            return ExistingStore(encoder,path,batch,ns)
        with patch.object(native,'get_embedding_store',store):
            super().__init__(*args,**kwargs)
    def add_synonymy_edges(self,query_node_keys=None):
        def bounded(**args):
            return knn(**args,folder=self.working_dir,threshold=self.global_config.synonymy_edge_sim_threshold)
        with patch.object(native,'retrieve_knn',bounded):
            super().add_synonymy_edges(query_node_keys)
        self.entity_embedding_store.embeddings=None
        self.entity_id_to_row=None
        gc.collect()
        print('HIPPO_KNN_DONE',available(),flush=True)
    def save_igraph(self):
        # Edge contributions have been merged into the graph at this point.
        self.node_to_node_stats={}
        self._fact_edge_source_counts={}
        self._passage_edge_sources={}
        self._synonym_edge_scores={}
        gc.collect()
        print('HIPPO_SAVING',self.graph.vcount(),self.graph.ecount(),available(),flush=True)
        super().save_igraph()
    def prepare_retrieval_objects(self):
        super().prepare_retrieval_objects()
        for store,arr in ((self.entity_embedding_store,self.entity_embeddings),
                          (self.chunk_embedding_store,self.passage_embeddings),
                          (self.fact_embedding_store,self.fact_embeddings)):
            store.embeddings=arr
