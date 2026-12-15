#!/usr/bin/env python3
"""TRN-R1-Zero GRPO (reduced budget config, vLLM on one GPU + LoRA training on another).

Config (agreed):
  LoRA r=16 alpha=32 dropout=0, language-model layers only (verified in vLLM)
  3,785 prompts, 1 pass, lr 1e-6, KL 0.001 (low_var_kl), clip 0.2
  sampling batch = 32 prompts (32*8=256 answers); mini-batch = 8 prompts (64 answers)
  micro-batch = 1 answer; grad accumulation to fill the mini-batch
  max prompt 4096, max new 2048, n=8
  save every 20 sampling batches (adapter + optimizer + rng + data position)
"""
import argparse, atexit, gc, json, math, os, random, signal, subprocess, sys, time, urllib.request
from pathlib import Path
import gzip, urllib.error
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = W + "/trn"
sys.path.insert(0, W + "/shared")
from grpo_utils import completion_logprobs  # noqa: E402
sys.path.insert(0, REPO)
from trn_r1_zero.reward.nc_margin import compute_score as margin_score  # noqa: E402

LM_ONLY = (r".*language_model\.(?!.*lm_head).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|"
           r"down_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)$")


def post(url, payload, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r) if url.endswith("/completions") else r.read().decode()


def wait_health(port, srv, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if srv.poll() is not None:
            return False
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3)
            return True
        except Exception:
            time.sleep(5)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=W + "/datasets/trn/verl_aug1/train.parquet")
    ap.add_argument("--out", default=W + "/runs/trn")
    ap.add_argument("--gpu-train", default="1")
    ap.add_argument("--gpu-rollout", default="2")
    ap.add_argument("--port", type=int, default=18210)
    ap.add_argument("--batch-prompts", type=int, default=32)
    ap.add_argument("--mini-prompts", type=int, default=8)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--kl", type=float, default=0.001)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--max-prompt", type=int, default=4096)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--max-batches", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    run = Path(args.out)
    assert args.max_new == 2048 and args.max_batches == -1 and args.seed == 43
    assert os.environ['CUDA_VISIBLE_DEVICES'] == args.gpu_train != args.gpu_rollout
    config=dict(vars(args),enable_thinking=False,sampler_seed=0)
    (run/'config.json').write_text(json.dumps(config,indent=2))
    ckpt_dir = os.path.join(args.out, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

    df = pd.read_parquet(args.data)
    from datasets import load_from_disk
    metadata=load_from_disk(W+'/datasets/trn/prompts_aug1/multi_train_nei3_prompts')['train']
    assert len(df)==len(metadata)==3785
    node_map=[]
    for (_,row),item in zip(df.iterrows(),metadata):
        assert row['prompt'][1]['content']==item['problem'] and str(row['reward_model']['ground_truth'])==str(item['solution'])
        node_map.append((item['dataset_name'],int(item['idx'])))
    from collections import defaultdict
    by_dataset=defaultdict(list)
    for dataset,nid in node_map: by_dataset[dataset].append(nid)
    assert len(by_dataset)==5
    for dataset,ids in by_dataset.items():
        split=json.loads((Path(W)/'data/new-splits'/(dataset+'.json')).read_text())
        assert split['seed']==43 and len(ids)==len(set(ids)) and set(ids)==set(split['train_ids'])
    print("VERIFIED_TRAIN_NODES",len(node_map),flush=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = args.gpu_rollout
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "true"
    env["PATH"] = os.path.dirname(sys.executable) + ":" + env.get("PATH", "")
    logf = open(os.path.join(args.out, "vllm_server.log"), "w")
    srv = subprocess.Popen([os.path.join(os.path.dirname(sys.executable), "vllm"), "serve", W + "/models/Qwen3.5-4B",
                            "--host","127.0.0.1","--seed","0","--port", str(args.port), "--dtype", "bfloat16",
                            "--max-model-len", str(args.max_prompt + args.max_new + 8),
                            "--gpu-memory-utilization", "0.85", "--enable-lora",
                            "--max-lora-rank", "16", "--max-loras", "1",
                            "--limit-mm-per-prompt", '{"image":0,"video":0}', "--enforce-eager",
                            "--disable-log-stats"], env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    def cleanup_server():
        try:
            os.killpg(srv.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        logf.close()
    atexit.register(cleanup_server)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if not wait_health(args.port, srv):
        print("vLLM failed", flush=True); srv.kill(); sys.exit(1)
    print("vLLM ready", flush=True)

    # training GPU is fixed by the launcher (CUDA_VISIBLE_DEVICES); never change it in-process
    tok = AutoTokenizer.from_pretrained(W + "/models/Qwen3.5-4B")
    base = AutoModelForImageTextToText.from_pretrained(W + "/models/Qwen3.5-4B", dtype=torch.bfloat16,
                                                       attn_implementation="sdpa").to("cuda")
    base.gradient_checkpointing_enable(); base.enable_input_require_grads()
    lcfg = LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.0,
                      bias="none", target_modules=LM_ONLY)
    if args.resume and os.path.isdir(args.resume):
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, args.resume, is_trainable=True)
    else:
        model = get_peft_model(base, lcfg)
    model.train()
    model.config.use_cache = False
    assert model.training and model.is_gradient_checkpointing
    print("TRAIN_MODE", model.training, "CHECKPOINTING", model.is_gradient_checkpointing, flush=True)
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                            betas=(0.9, 0.95))
    start_batch = 0
    perm = np.random.permutation(len(df))
    if args.resume:
        st = torch.load(os.path.join(args.resume, "trainer_state.pt"), map_location="cpu",weights_only=False)
        torch.cuda.set_rng_state(st["cuda_rng"])
        opt.load_state_dict(st["optimizer"])
        start_batch = st["batch"]
        perm = st["perm"]; torch.set_rng_state(st["torch_rng"])
        np.random.set_state(st["np_rng"]); random.setstate(st["py_rng"])
        print("resumed at batch", start_batch, flush=True)

    order=[dict(dataset=node_map[i][0],node_id=node_map[i][1],row=int(i)) for i in perm]
    (run/'train_order.json').write_text(json.dumps(order))
    def save_ckpt(batch_idx, tag):
        target=Path(ckpt_dir)/tag
        d=target.with_name(tag+".writing")
        d.mkdir()
        model.save_pretrained(d)
        torch.save({"optimizer": opt.state_dict(), "batch": batch_idx, "perm": perm,
                    "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state(),
                    "py_rng": random.getstate(),"cuda_rng":torch.cuda.get_rng_state()}, os.path.join(d, "trainer_state.pt"))
        d.rename(target)
        return target

    previous_adapter = None
    def load_into_vllm(path, name):
        nonlocal previous_adapter
        if previous_adapter:
            post(f"http://127.0.0.1:{args.port}/v1/unload_lora_adapter",{"lora_name":previous_adapter},timeout=180)
        post(f"http://127.0.0.1:{args.port}/v1/load_lora_adapter",{"lora_name":name,"lora_path":path},timeout=180)
        previous_adapter=name

    nb = math.ceil(len(df) / args.batch_prompts)
    if args.max_batches > 0:
        nb = min(nb, start_batch + args.max_batches)
    print("sampling batches", nb, "mini-batches/step", args.batch_prompts // args.mini_prompts, flush=True)

    for b in range(start_batch, nb):
        t0 = time.time()
        idx = perm[b * args.batch_prompts:(b + 1) * args.batch_prompts]
        rows = df.iloc[idx].to_dict("records")
        # (re)load current policy into vLLM for this sampling batch
        adir = os.path.join(ckpt_dir, "live")
        model.save_pretrained(adir)
        load_into_vllm(adir, f"trn-b{b+1}")
        print("[b%d] adapter synced %.0fs" % (b + 1, time.time() - t0), flush=True)
        prompts = [tok.apply_chat_template([{"role": "system", "content": r["prompt"][0]["content"]},
                                             {"role": "user", "content": r["prompt"][1]["content"]}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
        # keep first half + last half when over budget (consistent for rollout and training)
        trunc = []
        for p in prompts:
            pid = tok(p, add_special_tokens=False).input_ids
            if len(pid) > args.max_prompt:
                h = args.max_prompt // 2
                pid = pid[:h] + pid[-(args.max_prompt - h):]
                p = tok.decode(pid)
            trunc.append(p)
        prompts = trunc
        prompt_ids = [tok(p, add_special_tokens=False).input_ids for p in prompts]
        # text the template prefills after the assistant header (e.g. "<think>\n");
        # it is part of the model's output and must be scored together with the completion
        prefills = [p.split("<|im_start|>assistant\n")[-1] if "<|im_start|>assistant\n" in p else ""
                    for p in prompts]
        out = post(f"http://127.0.0.1:{args.port}/v1/completions",
                   {"model": previous_adapter, "prompt": prompt_ids, "n": args.n, "temperature": args.temp,
                    "max_tokens": args.max_new, "logprobs": 0, "return_token_ids": True}, timeout=7200)
        B, N = len(rows), args.n
        assert len(out['choices'])==B*N
        assert all(s.strip().endswith('</think>') for s in prefills)
        print("[b%d] rollout done %.0fs" % (b + 1, time.time() - t0), flush=True)
        comps = [[out["choices"][i * N + j]["text"] for j in range(N)] for i in range(B)]
        old_lp = [[np.asarray(out["choices"][i * N + j]["logprobs"]["token_logprobs"], dtype=np.float32)
                   for j in range(N)] for i in range(B)]
        completion_ids = [[out["choices"][i * N + j]["token_ids"] for j in range(N)] for i in range(B)]
        rewards = np.zeros((len(rows), args.n), dtype=np.float32)
        accs = np.zeros((len(rows), args.n), dtype=np.float32)
        fmts = np.zeros((len(rows), args.n), dtype=np.float32)
        hard = np.array([float(r["extra_info"].get("hardness_score", 0.0)) for r in rows], dtype=np.float32)
        trunc = np.zeros((len(rows), args.n), dtype=np.float32)
        from trn_r1_zero.reward.nc import extract_solution
        records=[]
        counts={name:len(json.loads((Path(W)/'datasets/common'/name/'label_names.json').read_text())) for name in by_dataset}
        samples = []
        for i, r in enumerate(rows):
            for j in range(args.n):
                full_text = prefills[i] + comps[i][j]
                res = margin_score(data_source=r["data_source"], solution_str=full_text,
                                   ground_truth=r["reward_model"]["ground_truth"],
                                   extra_info=r["extra_info"])
                rewards[i, j] = float(res["score"])
                accs[i, j] = float(res["acc_score"])
                fmts[i, j] = 1.0 if float(res["format_score"]) > 0 else 0.0
                choice=out['choices'][i*N+j]
                ntok=len(completion_ids[i][j])
                assert ntok==len(old_lp[i][j]) and np.isfinite(old_lp[i][j]).all()
                trunc[i,j]=choice['finish_reason']=='length'
                dataset,nid=node_map[idx[i]]
                pred=extract_solution(full_text)
                records.append(dict(dataset=dataset,node_id=nid,sample=j,pred=pred,gold=r['reward_model']['ground_truth'],
                    valid=pred in {str(k) for k in range(counts[dataset])},correct=bool(accs[i,j]),raw=comps[i][j],
                    prefill=prefills[i],finish_reason=choice['finish_reason'],tokens=ntok,hardness=float(hard[i])))
                if len(samples) < 3 and hard[i] > 0 and float(res["acc_score"]) > 0:
                    samples.append({"dataset": r["data_source"], "hardness": float(hard[i]),
                                    "gold": r["reward_model"]["ground_truth"],
                                    "reward": float(res["score"]), "acc": float(res["acc_score"]),
                                    "ntok": ntok, "text": full_text})
        if samples:
            with open(os.path.join(args.out, "completion_samples.jsonl"), "a") as sf:
                for s in samples:
                    sf.write(json.dumps(s, ensure_ascii=False) + "\n")
        mu = rewards.mean(1, keepdims=True); sd = rewards.std(1, keepdims=True)
        adv = (rewards - mu) / (sd + 1e-4)
        adv[sd[:, 0] == 0] = 0.0
        nz = float((adv != 0).mean())
        # Keep the sampled tokens so a failed training batch can be replayed without sampling again.
        with gzip.open(run/f"rollout_{b+1:04d}.json.gz.writing","wt",compresslevel=3) as f:
            json.dump({"records":records,"prompt_ids": prompt_ids, "completion_ids": completion_ids,
                       "old_lp": [[x.tolist() for x in row] for row in old_lp],
                       "adv": adv.tolist(), "rewards": rewards.tolist()}, f)
        (run/f"rollout_{b+1:04d}.json.gz.writing").rename(run/f"rollout_{b+1:04d}.json.gz")
        # mini-batch updates
        nmini = math.ceil(B / args.mini_prompts)
        opt.zero_grad(set_to_none=True)
        for m in range(nmini):
            lo, hi = m * args.mini_prompts, min(B, (m + 1) * args.mini_prompts)
            nseq = 0
            for i in range(lo, hi):
                pre = prompt_ids[i]
                for j in range(args.n):
                    cid = completion_ids[i][j]
                    if not cid:
                        continue
                    ids = torch.tensor([pre + cid], device="cuda")
                    if nseq == 0:
                        print("[pre] ids=%d pre=%d cid=%d alloc=%.1fG gc=%s maxp=%d" % (
                            ids.shape[1], len(pre), len(cid), torch.cuda.memory_allocated() / 2**30,
                            str(model.base_model.model.is_gradient_checkpointing), args.max_prompt), flush=True)
                    with torch.no_grad(), model.disable_adapter():
                        ref_lp = completion_logprobs(model, ids, len(cid))
                    if nseq == 0:
                        print("[s1] after ref %.1fG max %.1fG" % (torch.cuda.memory_allocated()/2**30, torch.cuda.max_memory_allocated()/2**30), flush=True)
                    new_lp = completion_logprobs(model, ids, len(cid))
                    if nseq == 0:
                        print("[s2] after policy %.1fG max %.1fG" % (torch.cuda.memory_allocated()/2**30, torch.cuda.max_memory_allocated()/2**30), flush=True)
                    old = old_lp[i][j]
                    if len(old) != len(cid):
                        raise ValueError(f"rollout token/logprob mismatch: {len(cid)} vs {len(old)}")
                    old_t = torch.tensor(old[-new_lp.shape[1]:], device="cuda", dtype=torch.float32)
                    ratio = torch.exp(new_lp - old_t)
                    clipped = torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip)
                    pg = -torch.min(ratio * adv[i, j], clipped * adv[i, j]).mean()

                    kl = (ref_lp - new_lp).exp() - (ref_lp - new_lp) - 1
                    loss = pg / ((hi - lo) * args.n) + args.kl * kl.mean() / ((hi - lo) * args.n)
                    loss.backward()
                    del loss, new_lp, ref_lp, kl, pg, ratio, clipped, old_t, ids
                    if nseq == 0:
                        print("[mem] after first backward: max %.1fG alloc %.1fG" % (
                            torch.cuda.max_memory_allocated() / 2**30,
                            torch.cuda.memory_allocated() / 2**30), flush=True)
                    nseq += 1
                    if nseq % 16 == 0:
                        torch.cuda.synchronize()
                        print("MEM", b + 1, m + 1, nseq, "allocated_GiB", round(torch.cuda.memory_allocated()/2**30,3), "peak_GiB", round(torch.cuda.max_memory_allocated()/2**30,3), flush=True)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True)
            opt.step(); opt.zero_grad(set_to_none=True)
            print("[b%d] update %d/%d done %.0fs" % (b + 1, m + 1, nmini, time.time() - t0), flush=True)
        with (run/'metrics.jsonl').open('a') as f:
            print(json.dumps(dict(batch=b+1,prompts=B,trajectories=B*N,updates=nmini,correct=int(accs.sum()),
                valid=sum(x['valid'] for x in records),truncated=int(trunc.sum()),format_ok=int(fmts.sum()),
                reward=float(rewards.mean()),nonzero_adv=nz)),file=f)
        if (b + 1) % 5 == 0 or b == start_batch:
            print("batch %d/%d reward %.4f acc %.4f fmt %.4f hard %.4f trunc %.3f nonzero_adv %.3f time %.0fs" %
                  (b + 1, nb, rewards.mean(), accs.mean(), fmts.mean(), hard.mean(),
                   trunc.mean(), nz, time.time() - t0), flush=True)
        if b == 0 or (b + 1) % args.save_every == 0:
            p = save_ckpt(b + 1, "step%04d" % (b + 1))
            print("SAVED", p, flush=True)
    final = save_ckpt(nb, "final")
    print("TRN_GRPO_DONE", final, flush=True)
    cleanup_server()


if __name__ == "__main__":
    main()
