"""Retain the native HippoRAG synonym loop's ordered candidates in bounded arrays."""
import hashlib,os,re,time
from pathlib import Path
import numpy as np
from common import read,write,space

def digest(x):
    return hashlib.sha256(memoryview(x).cast('B')).hexdigest()

def guard():
    space()
    gib=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/1024**2
    if gib<7:raise RuntimeError('Low available memory during graph assembly')
    return round(gib,2)

def vec_hash(ids):
    h=hashlib.sha256()
    for s in ids:h.update(s.encode()+b'\0')
    return h.hexdigest()

def version(path):
    stat=path.stat()
    return [stat.st_size,stat.st_mtime_ns]

def save_array(path,x):
    tmp=path.with_suffix('.unfinished')
    with tmp.open('wb') as f:
        np.save(f,x,allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)

def select(offset,ids,score,start,enabled,nonempty,threshold):
    # Native top-k contains unique IDs. At most one self and one empty string can
    # precede the first 100 eligible neighbors. Validate that premise on every row.
    n=len(offset)-1
    assert len(ids)==len(score)==offset[-1] and offset[0]==0 and (np.diff(offset)>=0).all()
    assert ids.dtype==np.int32 and score.dtype==np.float32
    assert (ids>=0).all() and (ids<len(nonempty)).all() and np.isfinite(score).all()
    if not len(ids):return np.empty((0,3),dtype=np.uint32)
    assert float(score.min())>=threshold
    take=np.minimum(np.diff(offset),102)
    row=np.repeat(np.arange(n),take)
    pos=offset[row]+np.arange(len(row))-np.repeat(np.cumsum(take)-take,take)
    dst=ids[pos]
    src=row+start
    good=(dst!=src)&nonempty[dst]
    count=np.bincount(row[good],minlength=n)
    assert ((np.diff(offset)<=102)|(count>=100)).all()
    pos=pos[good];src=src[good];dst=dst[good]
    rank=np.arange(len(src))-np.repeat(np.cumsum(count)-count,count)
    keep=(rank<100)&enabled[src]
    src=src[keep];dst=dst[keep]
    return np.column_stack((src,dst,score[pos[keep]].view(np.uint32))).astype(np.uint32)

def build(folder,ids,texts,settings):
    root=Path(folder)/'knn-blocks-v1'
    area=Path(folder)/'edge-blocks-v2'
    area.mkdir(exist_ok=True)
    assert len(ids)==len(texts) and read(root/'settings.json')==settings
    meta=dict(schema=2,config=settings,order=vec_hash(ids),n=len(ids))
    if (area/'meta.json').exists():assert read(area/'meta.json')==meta
    else:write(area/'meta.json',meta)
    enabled=np.fromiter((len(re.sub('[^A-Za-z0-9]','',t))>2 for t in texts),dtype=bool,count=len(texts))
    nonempty=np.array([t!='' for t in texts])
    qn=settings['query']
    assert (~nonempty).sum()<=1
    pieces=[]
    for start in range(0,len(ids),qn):
        source=root/f'{start:08d}.npz'
        out=area/f'{start:08d}.npy'
        stamp=out.with_suffix('.json')
        stat=version(source)
        if stamp.exists() and out.exists() and read(stamp)['source']==stat:
            record=read(stamp)
        else:
            with np.load(source,allow_pickle=False) as b:
                offset=b['offsets']
                assert len(offset)==min(qn,len(ids)-start)+1
                rows=select(offset,b['ids'],b['scores'],start,enabled,nonempty,settings['threshold'])
            assert stat==version(source)
            save_array(out,rows)
            record=dict(source=stat,count=len(rows),sha=digest(rows.ravel()))
            write(stamp,record)
        pieces.append(record)
        if len(pieces)%50==0 or start+qn>=len(ids):
            progress=dict(blocks=len(pieces),kept=sum(r['count'] for r in pieces),completed=min(len(ids),start+qn),total=len(ids),available=guard(),at=time.time())
            write(area/'progress.json',progress)
            print('EDGE_BLOCKS',progress,flush=True)
    write(area/'ready.json',dict(meta=meta,pieces=pieces))
    return area
