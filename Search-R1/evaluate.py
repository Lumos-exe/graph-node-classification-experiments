"""Evaluate the specified trained LoRA with the same protocol as training."""
import sys, argparse, atexit, hashlib, json, os, signal, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from train import W, Retriever, post, wait_health, compute_score_em
from protocol import PROTOCOL, rollouts, statistics


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--adapter', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gpu', default='3')
    ap.add_argument('--port', type=int, default=18439)
    ap.add_argument('--max-new', type=int, default=2048)
    ap.add_argument('--batch', type=int, default=16)
    args=ap.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    adapter=Path(args.adapter).resolve()
    digest=hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest()
    cfg=dict(adapter=str(adapter),adapter_sha256=digest,max_new=args.max_new,
             max_turns=2,topk=3,thinking=False,protocol=PROTOCOL,max_prompt=2048,max_context=16384)
    expected=dict(protocol=PROTOCOL, batch=119, total=119, sha256=digest,
                  max_new=args.max_new, max_prompt=2048, max_context=16384)
    if json.loads((adapter/'protocol.json').read_text()) != expected:
        raise ValueError('Expected matching final Search-R1 weights and generation settings')
    cfgpath=out/'eval_config.json'
    if not cfgpath.exists() and any(out.glob('pred_*.jsonl')):
        raise ValueError('Unidentified predictions already exist')
    if cfgpath.exists() and json.loads(cfgpath.read_text()) != cfg:
        raise RuntimeError('Refusing to mix predictions from different evaluation configurations')
    cfgpath.write_text(json.dumps(cfg,indent=2))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu,VLLM_ALLOW_RUNTIME_LORA_UPDATING='true',
             VLLM_USE_FLASHINFER_SAMPLER='0')
    log=open(out/'vllm_server.log','a')
    srv=subprocess.Popen([os.path.join(os.path.dirname(sys.executable),'vllm'),'serve',W+'/models/Qwen3.5-4B',
        '--port',str(args.port),'--dtype','bfloat16','--max-model-len','16384',
        '--max-num-seqs','32','--gpu-memory-utilization','0.85','--enable-lora',
        '--max-lora-rank','16','--max-loras','1','--enforce-eager',
        '--limit-mm-per-prompt','{"image":0,"video":0}','--disable-log-stats'],
        env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    def cleanup():
        try:os.killpg(srv.pid,signal.SIGTERM)
        except ProcessLookupError:pass
    atexit.register(cleanup)
    signal.signal(signal.SIGTERM,lambda *_:exit(143))
    if not wait_health(args.port):raise RuntimeError('Evaluation vLLM failed to start')
    url=f'http://127.0.0.1:{args.port}'
    post(url+'/v1/load_lora_adapter',dict(lora_name='cur',lora_path=str(adapter)),timeout=180)
    print('EVALUATING_TRAINED_LORA',str(adapter),digest,flush=True)
    tok=AutoTokenizer.from_pretrained(W+'/models/Qwen3.5-4B')
    et=AutoTokenizer.from_pretrained(W+'/models/e5-base-v2')
    em=AutoModel.from_pretrained(W+'/models/e5-base-v2').eval()  # CPU, leaves GPU to rollout
    frame=pd.read_parquet(W+'/datasets/search_r1/test/all.parquet')
    assert len(frame)==25000
    summary={}
    for name,group in frame.groupby('data_source',sort=False):
        rows=group.to_dict('records');assert len(rows)==5000
        target_ids={int(r['extra_info']['index']) for r in rows};assert len(target_ids)==5000
        path=out/f'pred_{name}.jsonl'
        done={}
        if path.exists():
            for line in path.open():
                r=json.loads(line);nid=int(r['node_id'])
                if nid in done:raise RuntimeError('Duplicate saved node')
                done[nid]=r
        if not set(done).issubset(target_ids):raise RuntimeError('Saved IDs differ from test split')
        pending=[r for r in rows if int(r['extra_info']['index']) not in done]
        retriever={name:Retriever(name,et,em,'cpu')}
        with path.open('a') as f:
            for lo in range(0,len(pending),args.batch):
                chunk=pending[lo:lo+args.batch]
                prompts,states=rollouts(post,url,tok,chunk,retriever,1,2,args.max_new,2048,16384,0.)
                for row,prompt,state in zip(chunk,prompts,states):
                    raw=''.join(t['text'] for t in state['turns'])
                    gold=row['reward_model']['ground_truth']
                    ok=bool(compute_score_em(prompt+raw,gold)) if state['prediction'] is not None else False
                    target = gold['target']
                    if isinstance(target, (list, tuple, np.ndarray)):
                        if len(target) != 1:
                            raise ValueError(f'Expected one node class, got {target!r}')
                        target = target[0]
                    record=dict(dataset=name,node_id=int(row['extra_info']['index']),gold=target,
                        pred=state['prediction'],raw=raw,correct=ok,searches=state['searches'],
                        actions=[t['action'] for t in state['turns']],
                        finish_reasons=[t['finish_reason'] for t in state['turns']])
                    f.write(json.dumps(record,ensure_ascii=False)+'\n');done[record['node_id']]=record
                f.flush()
                print('EVAL_PROGRESS',name,len(done),'/5000',json.dumps(statistics(states)),flush=True)
        assert len(done)==5000
        c=sum(r['correct'] for r in done.values())
        summary[name]=dict(n=5000,correct=c,accuracy=c/5000)
        print('DATASET_DONE',name,json.dumps(summary[name]),flush=True)
    total=sum(v['correct'] for v in summary.values())
    (out/'accuracy.json').write_text(json.dumps(dict(summary=summary,overall_n=25000,
        overall_correct=total,overall_accuracy=total/25000),indent=2))
    print('SEARCH_EVAL_DONE',total,'/25000',flush=True)


if __name__=='__main__':main()
