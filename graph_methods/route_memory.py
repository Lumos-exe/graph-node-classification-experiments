"""Memory-bounded storage for RouteRAG's arXiv graph. Uses the original graph/search policy."""
from pathlib import Path
from unittest.mock import patch
import gc, hashlib, importlib, json, os, re
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from common import read, write, space
from routerag.embedding_store import EmbeddingStore
from routerag.utils.misc_utils import compute_mdhash_id
native=importlib.import_module('routerag.RouteRAG')

def room(gib=14):
    space()
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:') and int(line.split()[1]) < gib*1024**2:
            raise RuntimeError('Host memory running low during RouteRAG indexing')

class BlockStore(EmbeddingStore):
    block=8192  # aligned with the existing 16-example E5 batches
    def _load_data(self):
        self.hash_ids,self.texts,self.embeddings=[],[],[]
        self.hash_id_to_row,self.hash_id_to_idx={},{}
        p=Path(self.filename)
        if self.namespace=='fact':
            self.parts=p.parent/'checked-blocks-v1'
            self.parts.mkdir(exist_ok=True)
            # A previous interrupted monolithic write remains untouched.
            paths=sorted(self.parts.glob('part-*.parquet'))
        else:
            paths=[p]
        # An existing graph only needs the text/ID lookup while restoring its edges.
        # Stream the vectors later, directly in the original row order. Do not keep
        # a second set of several million vector objects during retrieval.
        self.deferred_paths=paths if (p.parent.parent/'compact-v1'/'complete.json').is_file() else None
        columns=['hash_id','content'] if self.deferred_paths else None
        for path in paths:
            room()
            reader=pq.ParquetFile(path)
            for b in reader.iter_batches(batch_size=self.block,use_threads=False,columns=columns):
                ids=b.column('hash_id').to_pylist()
                texts=b.column('content').to_pylist()
                assert all(h==compute_mdhash_id(t,prefix=self.namespace+'-') for h,t in zip(ids,texts))
                v=() if self.deferred_paths else self._vectors(b)
                self._append(ids,texts,v)
            reader.close()
        print('arxiv loaded',self.namespace,len(self.hash_ids),flush=True)

    @staticmethod
    def _vectors(b):
        emb=b.column('embedding')
        assert emb.null_count==0 and emb.flatten().null_count==0
        v=emb.flatten().to_numpy().reshape(b.num_rows,768)
        assert v.dtype==np.float32 and np.isfinite(v).all()
        return v

    def _append(self,ids,texts,v):
        for h,t in zip(ids,texts):
            assert h not in self.hash_id_to_idx
            self.hash_id_to_idx[h]=len(self.hash_ids)
            self.hash_id_to_row[h]=dict(hash_id=h,content=t)
            self.hash_ids.append(h)
            self.texts.append(t)
        self.embeddings.extend(v)

    def insert_strings(self,texts):
        items={compute_mdhash_id(t,prefix=self.namespace+'-'):t for t in texts}
        if self.namespace!='fact':
            assert list(items)==self.hash_ids and self.texts==list(items.values()),self.namespace
            return
        order=self.parts/'order.json'
        if not order.exists():write(order,list(items))
        keys=read(order)
        assert len(keys)==len(items) and set(keys)==items.keys()
        assert keys[:len(self.hash_ids)]==self.hash_ids
        for pos in range(len(self.hash_ids),len(keys),self.block):
            room()
            ids=keys[pos:pos+self.block]
            batch=[items[h] for h in ids]
            v=self.embedding_model.batch_encode(batch)
            assert v.shape==(len(ids),768) and v.dtype==np.float32 and np.isfinite(v).all()
            tab=pa.table(dict(hash_id=ids,content=batch,
                embedding=pa.FixedSizeListArray.from_arrays(pa.array(v.ravel()),768)))
            dest=self.parts/f'part-{pos:09d}.parquet'
            tmp=dest.with_suffix('.tmp')
            pq.write_table(tab,tmp)
            assert pq.ParquetFile(tmp).read().equals(tab)
            tmp.replace(dest)
            self._append(ids,batch,v)
            print('arxiv fact vectors',len(self.hash_ids),'/',len(keys),flush=True)

    def get_embeddings(self,hash_ids,dtype=np.float32):
        if self.deferred_paths:
            assert hash_ids==self.hash_ids and dtype==np.float32
            result=np.empty((len(hash_ids),768),dtype=dtype)
            pos=0
            for path in self.deferred_paths:
                with pq.ParquetFile(path) as reader:
                    for b in reader.iter_batches(batch_size=self.block,use_threads=False,columns=['hash_id','embedding']):
                        end=pos+b.num_rows
                        assert b.column('hash_id').to_pylist()==hash_ids[pos:end]
                        result[pos:end]=self._vectors(b)
                        pos=end
            assert pos==len(hash_ids)
            return result
        if hash_ids==self.hash_ids:return np.asarray(self.embeddings,dtype=dtype)
        return super().get_embeddings(hash_ids,dtype)

def batches(vec,cfg,device):
    """Same normalization, matmul shapes, local and global top-k as retrieve_knn."""
    import torch
    v=torch.nn.functional.normalize(torch.as_tensor(vec,dtype=torch.float32),dim=1)
    k,qn,kn=cfg.synonymy_edge_topk,cfg.synonymy_edge_query_batch_size,cfg.synonymy_edge_key_batch_size
    for start in range(0,len(v),qn):
        room()
        q=v[start:start+qn].clone().to(device)
        scores,indices=[],[]
        for off in range(0,len(v),kn):
            key=v[off:off+kn].to(device)
            a,b=torch.topk(torch.mm(q,key.T),min(k,len(key)),dim=1,largest=True,sorted=True)
            scores.append(a)
            b+=off
            indices.append(b)
            del a,b,key
        s=torch.cat(scores,1)
        del scores
        ix=torch.cat(indices,1)
        del indices
        top,rank=torch.topk(s,min(k,s.size(1)),dim=1,largest=True,sorted=True)
        del s
        ids=ix.gather(1,rank).cpu().numpy()
        vals=top.cpu().numpy()
        del ix,rank,top,q
        yield start,ids,vals

def stream_edges(keys,texts,base,batch,threshold):
    # Existing pair updates retain their original insertion position. New pairs
    # are unique because each query and each candidate ID occurs only once.
    for start,indices,scores in batch:
        edges,weights=[],[]
        for i,(ns,ss) in enumerate(zip(indices,scores),start):
            if len(re.sub('[^A-Za-z0-9]','',texts[i]))<=2:continue
            count=0
            for j,score in zip(ns.tolist(),ss.tolist()):
                if score<threshold or count>100:break
                if j==i or texts[j]=='':continue
                pair=(keys[i],keys[j])
                if pair in base:base[pair]=score
                else:
                    edges.append((i,j))
                    weights.append(score)
                count+=1
        yield start+len(indices),edges,weights

class Route(native.RouteRAG):
    def prepare_retrieval_objects(self):
        super().prepare_retrieval_objects()
        for store,vectors in ((self.entity_embedding_store,self.entity_embeddings),
                              (self.chunk_embedding_store,self.passage_embeddings),
                              (self.fact_embedding_store,self.fact_embeddings)):
            if store.deferred_paths:
                store.embeddings=vectors
                store.deferred_paths=None

    def __init__(self,**kwargs):
        with patch.object(native,'EmbeddingStore',BlockStore):
            super().__init__(**kwargs)
        self.dir=Path(self.working_dir)/'compact-v1'
        self.dir.mkdir(exist_ok=True)
        self.saved=self.dir/'complete.json'
        if self.saved.exists():
            self.add_new_nodes()
            self.restore_edges()

    def add_synonymy_edges(self):
        # Keep vector computation out of native index()'s large temporary lists.
        self.build_pending=True

    def augment_graph(self):
        assert self.build_pending

    def save_igraph(self):
        # Only publish after the entire graph was reconstructed successfully.
        pass

    def index(self,docs):
        if self.saved.exists():return
        super().index(docs)
        assert self.build_pending
        gc.collect()
        room()
        self.add_new_nodes()
        keys=self.graph.vs['name']
        store=self.entity_embedding_store
        assert keys==store.hash_ids+self.chunk_embedding_store.hash_ids
        lookup={key:i for i,key in enumerate(keys)}
        stats=self.node_to_node_stats
        n=sum(a!=b for a,b in stats)
        cfg=self.global_config
        import torch
        device='cuda' if torch.cuda.is_available() else 'cpu'
        with (self.dir/'pairs').open('wb') as ef,(self.dir/'weights').open('wb') as wf:
            ef.seek(16*n)
            wf.seek(8*n)
            it=batches(store.get_embeddings(store.hash_ids),cfg,device)
            for count,edges,weights in stream_edges(store.hash_ids,store.texts,stats,it,cfg.synonymy_edge_sim_threshold):
                np.asarray(edges,dtype=np.int64).tofile(ef)
                np.asarray(weights,dtype=np.float64).tofile(wf)
                if count%10000==0 or count==len(store.hash_ids):
                    print('arxiv KNN',count,'/',len(store.hash_ids),flush=True)
            ef.seek(0)
            wf.seek(0)
            import array
            pairs=array.array('q')
            w=array.array('d')
            for (a,b),weight in stats.items():
                if a!=b:
                    pairs.extend((lookup[a],lookup[b]))
                    w.append(weight)
            assert len(w)==n
            pairs.tofile(ef)
            w.tofile(wf)
        stats.clear()
        del pairs,w,lookup,keys
        gc.collect()
        self.restore_edges()
        write(self.saved,dict(nodes=self.graph.vcount(),edges=self.graph.ecount(),order=self.order()))

    def order(self):
        h=hashlib.sha256()
        for key in self.graph.vs['name']:h.update(key.encode()+b'\n')
        return h.hexdigest()

    def restore_edges(self):
        assert self.graph.ecount()==0
        count=(self.dir/'weights').stat().st_size//8
        if self.saved.exists():
            assert read(self.saved)==dict(nodes=self.graph.vcount(),edges=count,order=self.order())
        pairs=np.memmap(self.dir/'pairs',mode='c',dtype=np.int64).reshape(-1,2)
        weights=np.memmap(self.dir/'weights',mode='c',dtype=np.float64)
        assert len(pairs)==len(weights)==count and pairs.min()>=0 and pairs.max()<self.graph.vcount()
        room(14+int(count*100/1024**3))
        self.graph.add_edges(pairs)
        # Assign to the entire sequence to avoid constructing a Python list of edge IDs.
        self.graph.es['weight']=weights.tolist()
        assert self.graph.ecount()==count
        print('arxiv graph ready',self.graph.vcount(),count,flush=True)
