"""TRN evaluation with two independent original groups on a single GPU."""
import os, time, signal, traceback, json, gzip, zlib, sys, hashlib
from contextlib import contextmanager
from common import BASE, S, G, QUAD, NAMES, Store, classes, finish_scores, read, score_dataset, space, splits, write


INPUT=BASE/'trn/eval_final_inputs'
EOS=248044

# The two decoders use the same HF/PEFT path as the isolated trn-stable replay.
def init(shared=None):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    torch.manual_seed(1024)
    if shared is None:
        from model import Model
        base=Model()
        model,tok=base.lm,base.tok
    else:
        path=S/'models/Qwen3.5-4B'
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        model=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,
                      attn_implementation='sdpa',local_files_only=True).eval()
    adapter=INPUT/'adapter'
    lm=PeftModel.from_pretrained(model,str(adapter),is_trainable=False).eval()
    if shared is not None:
        # Rebind all aliases, including tied embeddings. Buffers, KV and PEFT state are private.
        params=dict(lm.named_parameters(remove_duplicate=False))
        assert params.keys()==shared.keys()
        aliases={}
        for name,p in params.items():
            other=shared[name]
            assert other.is_cuda and p.shape==other.shape and p.dtype==other.dtype
            parent,_,attr=name.rpartition('.')
            if id(p) not in aliases:aliases[id(p)]=torch.nn.Parameter(other,requires_grad=False)
            setattr(lm.get_submodule(parent),attr,aliases[id(p)])
        del params,aliases
        lm.to('cuda')
        assert all(p.data_ptr()==shared[k].data_ptr() for k,p in lm.named_parameters())
    saved=load_file(adapter/'adapter_model.safetensors')
    live=get_peft_model_state_dict(lm)
    assert live.keys()==saved.keys() and all(torch.equal(v.detach().cpu(),saved[k]) for k,v in live.items())
    tok.padding_side='left'
    assert tok.eos_token_id==tok.pad_token_id==EOS and lm.generation_config.eos_token_id in (EOS,[EOS])
    torch.cuda.synchronize()
    return lm,tok

def generate(model, batch, limit):
    import torch
    from transformers import GenerationConfig
    lm,tok=model
    assert len(batch)==4
    x=tok.pad({'input_ids':[r['tokens'] for r in batch]},padding=True,return_tensors='pt').to('cuda')
    gc=GenerationConfig(do_sample=False,max_new_tokens=limit,pad_token_id=tok.pad_token_id,
                        eos_token_id=lm.generation_config.eos_token_id,use_cache=True)
    with torch.inference_mode():
        seqs=lm.generate(**x,generation_config=gc,logits_to_keep=1)[:,x.input_ids.shape[1]:].tolist()
    out=[]
    for r,seq in zip(batch,seqs,strict=True):
        assert EOS in seq or len(seq)==limit
        ids=seq[:seq.index(EOS)] if EOS in seq else seq
        out.append(dict(name=r['name'],node=r['node'],ids=ids,stop='eos' if EOS in seq else 'length',pred=None))
    return out

def second(conn,parent):
    import ctypes
    # Linux: the auxiliary decoder must also exit if the supervisor yields the GPU.
    if ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)!=0 or os.getppid()!=parent:return
    try:
        model=init(conn.recv())
        conn.send('ready')
        while True:
            task=conn.recv()
            if task is None:break
            conn.send(generate(model,*task))
    except (EOFError,BrokenPipeError):return
    except Exception:
        conn.send(dict(error=traceback.format_exc()))
        raise
    finally:conn.close()

def receive(conn):
    if not conn.poll(1200):raise TimeoutError('second decoder')
    response=conn.recv()
    if isinstance(response,dict):raise RuntimeError(response['error'])
    return response

@contextmanager
def decoders():
    import torch.multiprocessing as mp
    model=init()
    ctx=mp.get_context('spawn')
    conn,child=ctx.Pipe()
    proc=ctx.Process(target=second,args=(child,os.getpid()))
    proc.start()
    child.close()
    try:
        conn.send({k:p.detach() for k,p in model[0].named_parameters(remove_duplicate=False)})
        assert receive(conn)=='ready'
        yield model,conn,proc.pid
    finally:
        try:conn.send(None)
        except (EOFError,BrokenPipeError,OSError):pass
        conn.close()
        proc.join(12)
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
            if proc.is_alive():proc.kill();proc.join()

def pending(target,done):
    # Keep membership, left padding, and order of every original four-node group.
    assert len(target)%4==0 and len(set(target))==len(target) and done<=set(target)
    left=[]
    for i in range(0,len(target),4):
        group=target[i:i+4]
        n=sum(k in done for k in group)
        if n not in (0,4):raise ValueError('partial original group: preserve and investigate')
        if n==0:left.extend(group)
    return left

def insert_batch(store,name,items):
    assert len(items)==4 and name in NAMES
    with store.conn:
        store.conn.executemany("INSERT INTO records VALUES(?,?,'test',?)",
            [(name,k,zlib.compress(json.dumps(v,ensure_ascii=False).encode(),3)) for k,v in items])

def prompts(name,rows):
    return [dict(name=name,node=row['node_id'],tokens=row['ids']) for row in rows]

def together(model,conn,rows,limit):
    assert len(rows) in (4,8)
    if len(rows)==8:conn.send((rows[4:],limit))
    out=generate(model,rows[:4],limit)
    if len(rows)==8:out+=receive(conn)
    assert [(r['name'],r['node']) for r in out]==[(r['name'],r['node']) for r in rows]
    return out

def warmup(model,conn,rows):
    # Never commit a short replay or choose a setting by test accuracy.
    if len(rows)==4:rows=rows+rows
    ref=generate(model,rows[:4],24)+generate(model,rows[4:],24)
    if ref!=together(model,conn,rows,24):
        raise RuntimeError('4+4 prefix differs from serial inference on this host')
    return dict(groups=2,tokens_per_row=24,identical=True)

def make_records(tok,opts,rows,results):
    from validation import parse
    staged=[]
    for row,res in zip(rows,results,strict=True):
        assert row['node_id']==res['node'] and row['dataset']==res['name']
        ids=res['ids']
        reason=res['stop']
        assert (reason=='length' and len(ids)==2048) or (reason=='eos' and len(ids)<2048)
        raw=tok.decode(ids,skip_special_tokens=True)
        answer,pred=parse(raw,opts)
        staged.append((row['node_id'],dict(raw=raw,extracted=answer,pred=pred,neighbors=row['neighbors'],
                      gold_id=row['gold'],finish_reason=reason,input_tokens=len(row['ids']),original_input_tokens=row['raw_length'],
                      output_tokens=len(ids)+int(reason=='eos'),failure=None if pred is not None else 'missing_or_invalid_category')))
    return staged

def old_score(path,test,done):
    assert done==set(test)
    nodes=set()
    correct=missing=0
    with gzip.open(path,'rt') as fp:
        for line in fp:
            r=json.loads(line)
            assert r['node_id'] not in nodes and r['correct']==(r['pred']==r['gold'])
            nodes.add(r['node_id'])
            correct+=int(r['correct'])
            missing+=int(r['pred'] is None)
    assert nodes==done
    return dict(correct=correct,total=len(test),accuracy=correct/len(test),missing=missing)

def evaluate():
    import torch,transformers
    from validation import verify,sha
    work=BASE/'trn-final'
    work.mkdir(parents=True,exist_ok=True)
    PLAN=sha(INPUT/'manifest.json')
    status=work/'pair-runtime.json'
    runtime=dict(gpu=os.environ.get('CUDA_VISIBLE_DEVICES','default'),group_size=4,workers=2,
                 started=time.time(),pid=os.getpid(),torch=torch.__version__,transformers=transformers.__version__)
    def note(phase,**kwargs):
        runtime.update(phase=phase,at=time.time(),**kwargs)
        write(status,runtime)
        print('TRN_PAIR',phase,kwargs,flush=True)
    note('verifying')
    manifest=verify()
    meta=dict(weights=manifest['audit']['adapter_sha256'],inputs=PLAN,max_new_tokens=2048,
              enable_thinking=False,decode='greedy',batch_size=4,backend='HF PEFT',seed=1024)
    cfg=work/'eval_config.json'
    if cfg.exists():
        assert read(cfg)==meta, 'Incompatible checkpoint or frozen inputs'
    else:
        assert not (work/'records.sqlite').exists()
        write(cfg,meta)
    store=Store(work)
    note('loading',previous_rows=store.conn.execute("SELECT count(*) FROM records WHERE part='test'").fetchone()[0])
    scores={}
    with decoders() as (model,conn,child):
        lm,tok=model
        note('ready',child=child)
        checked=False
        for name in NAMES:
            opts=classes(name)
            _,test,_=splits(name)
            done=store.ids(name,'test')
            target=test
            needed=pending(target,done)
            previous=work/(name+'.predictions.jsonl.gz')
            if previous.exists():
                scores[name]=old_score(previous,test,done)
                continue
            selected=set(needed)
            with gzip.open(INPUT/(name+'.jsonl.gz'),'rt') as fp:
                rows=[r for r in map(json.loads,fp) if r['node_id'] in selected]
            assert [r['node_id'] for r in rows]==needed
            for i in range(0,len(rows),8):
                space()
                batch=rows[i:i+8]
                data=prompts(name,batch)
                if not checked:
                    note('checking',dataset=name)
                    note('verified',prefix=warmup(model,conn,data))
                    checked=True
                note('generating',dataset=name,offset=len(done)+i,size=len(data))
                t=time.monotonic()
                out=together(model,conn,data,2048)
                staged=make_records(tok,opts,batch,out)
                for j in range(0,len(staged),4):
                    insert_batch(store,name,staged[j:j+4])
                    completed=len(done)+i+j+4
                    write(work/'progress.json',dict(dataset=name,completed=completed,total=len(target)))
                note('committed',last_completed=completed,last_dataset=name,last_seconds=time.monotonic()-t)
            scores[name]=score_dataset(store,work,name,test)
    finish_scores(work,scores)
    store.conn.close()
    note('done')

if __name__=='__main__':
    evaluate()
