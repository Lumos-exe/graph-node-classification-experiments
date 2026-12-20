#!/usr/bin/env python3
"""Search-R1 GRPO (reduced budget): multi-turn search, E5 top-3, observation-masked loss."""
import argparse, atexit, gzip, hashlib, json, math, os, random, signal, subprocess, sys, time, urllib.request, urllib.error
import numpy as np, pandas as pd, torch, faiss
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForImageTextToText, AutoModel
from peft import LoraConfig, get_peft_model

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protocol import PROTOCOL, rollouts, statistics
from grpo_utils import advantages, completion_stats, denominators, schedule, token_loss
from reward import compute_score_em  # noqa: E402

LM_ONLY = (r".*language_model\.(?!.*lm_head).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|"
           r"down_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)$")


def post(url, payload, timeout=7200):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode('utf-8')
        if url.endswith('/v1/completions'):
            return json.loads(body)
        # vLLM adapter management succeeds with a plain-text HTTP 200 response.
        try: return json.loads(body)
        except json.JSONDecodeError: return {'message': body}


def wait_health(port, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); return True
        except Exception:
            time.sleep(5)
    return False


class Retriever:
    def __init__(self, name, tok, model, dev):
        self.index = faiss.read_index(f"{W}/datasets/search_r1/{name}/e5_Flat.index")
        self.corpus = [json.loads(l)["contents"] for l in open(f"{W}/datasets/search_r1/{name}/corpus.jsonl")]
        self.tok, self.model, self.dev = tok, model, dev

    @torch.no_grad()
    def search(self, q, k=3):
        enc = self.tok(["query: " + q], return_tensors="pt", padding=True, truncation=True,
                       max_length=512).to(self.dev)
        h = self.model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        e = torch.nn.functional.normalize(((h * m).sum(1) / m.sum(1)).float(), dim=1).cpu().numpy()
        D, I = self.index.search(e, k)
        return [self.corpus[i][:600].replace("\n", " ") for i in I[0] if i >= 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=W + "/datasets/search_r1/train/all.parquet")
    ap.add_argument("--out", default=W + "/runs/search_r1_off")
    ap.add_argument("--gpu-train", default="1")
    ap.add_argument("--gpu-rollout", default="2")
    ap.add_argument("--port", type=int, default=18220)
    ap.add_argument("--batch-prompts", type=int, default=32)
    ap.add_argument("--mini-prompts", type=int, default=8)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--kl", type=float, default=0.001)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--max-prompt", type=int, default=2048)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--vllm-util", type=float, default=0.85)
    ap.add_argument("--max-turns", type=int, default=2)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--max-batches", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--resume", default="")
    ap.add_argument("--max-context", type=int, default=16384)
    args = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_train:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the physical training GPU before launch")
    if (args.max_turns, args.topk, args.temp) != (2, 3, 1.0):
        raise ValueError('Expected two search rounds, top-3 and unit temperature')
    args.protocol = PROTOCOL
    args.thinking = False
    config = os.path.join(args.out, 'config.json')
    if args.resume:
        if os.path.realpath(os.path.dirname(args.resume.rstrip('/'))) != os.path.realpath(os.path.join(args.out, 'ckpt')):
            raise ValueError('Resume from the same training run')
        with open(os.path.join(args.resume, 'protocol.json')) as stream:
            manifest = json.load(stream)
        with open(os.path.join(args.resume, 'adapter_model.safetensors'), 'rb') as weights:
            if manifest['protocol'] != PROTOCOL or hashlib.file_digest(weights, 'sha256').hexdigest() != manifest['sha256']:
                raise ValueError('Checkpoint adapter mismatch')
        with open(config) as stream:
            previous = json.load(stream)
        for key, value in vars(args).items():
            if key not in ('resume', 'max_batches', 'gpu_train', 'gpu_rollout', 'port') and previous.get(key) != value:
                raise ValueError(f'Incompatible resume setting: {key}')
    elif os.path.isdir(args.out) and os.listdir(args.out):
        raise ValueError('Select a clean training directory')
    os.makedirs(args.out, exist_ok=True)
    ckpt_dir = os.path.join(args.out, "ckpt"); os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f: json.dump(vars(args), f, indent=2)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

    df = pd.read_parquet(args.data)
    print("prompts", len(df), flush=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = args.gpu_rollout
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "true"
    env["PATH"] = os.path.dirname(sys.executable) + ":" + env.get("PATH", "")
    logf = open(os.path.join(args.out, "vllm_server.log"), "w")
    srv = subprocess.Popen([os.path.join(os.path.dirname(sys.executable), "vllm"), "serve", W + "/models/Qwen3.5-4B",
                            "--port", str(args.port), "--dtype", "bfloat16", "--max-model-len", str(args.max_context), "--max-num-seqs", "64",
                            "--gpu-memory-utilization", str(args.vllm_util), "--enable-lora", "--max-lora-rank", "16",
                            "--max-loras", "1", "--limit-mm-per-prompt", '{"image":0,"video":0}',
                            "--enforce-eager", "--disable-log-stats"], env=env, stdout=logf,
                           stderr=subprocess.STDOUT, start_new_session=True)
    def cleanup():
        try: os.killpg(srv.pid, signal.SIGTERM)
        except ProcessLookupError: pass
    atexit.register(cleanup)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if not wait_health(args.port):
        print("vLLM failed", flush=True); srv.kill(); sys.exit(1)
    print("vLLM ready", flush=True)

    # training GPU is fixed by the launcher (CUDA_VISIBLE_DEVICES); never change it in-process
    tok = AutoTokenizer.from_pretrained(W + "/models/Qwen3.5-4B")
    e5tok = AutoTokenizer.from_pretrained(W + "/models/e5-base-v2")
    e5 = AutoModel.from_pretrained(W + "/models/e5-base-v2", dtype=torch.bfloat16).to("cuda").eval()
    base = AutoModelForImageTextToText.from_pretrained(W + "/models/Qwen3.5-4B", dtype=torch.bfloat16,
                                                       attn_implementation="sdpa").to("cuda")
    base.gradient_checkpointing_enable(); base.enable_input_require_grads()
    if args.resume:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, args.resume, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.0,
                                                bias="none", target_modules=LM_ONLY))
    model.train()
    model.config.use_cache = False
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)
    perm = np.random.permutation(len(df))
    nb = math.ceil(len(df) / args.batch_prompts)
    print("sampling batches", nb, flush=True)

    scheduler = schedule(opt, nb)
    total_batches = nb
    start_batch = 0
    if args.resume:
        state = torch.load(os.path.join(args.resume, "trainer_state.pt"), map_location="cpu", weights_only=False)
        if state.get('protocol') != PROTOCOL or state.get('total_batches') != nb:
            raise ValueError('Incompatible checkpoint')
        scheduler.load_state_dict(state['scheduler'])
        opt.load_state_dict(state['optimizer']); start_batch=state['batch']; perm=state['perm']
        if scheduler.last_epoch != start_batch or manifest['batch'] != start_batch:
            raise ValueError('Checkpoint scheduler mismatch')
        torch.set_rng_state(state['torch_rng']); np.random.set_state(state['np_rng']); random.setstate(state['py_rng'])
        if 'cuda_rng' in state: torch.cuda.set_rng_state(state['cuda_rng'])
    if args.max_batches > 0: nb = min(nb, start_batch + args.max_batches)
    retriever_cache = {}

    def save_ckpt(b, tag):
        d = os.path.join(ckpt_dir, tag); os.makedirs(d, exist_ok=True)
        model.save_pretrained(d)
        torch.save({"scheduler": scheduler.state_dict(), "protocol": PROTOCOL, "total_batches": total_batches,
                    "optimizer": opt.state_dict(), "batch": b, "perm": perm,
                    "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state(),
                    "py_rng": random.getstate(), "cuda_rng": torch.cuda.get_rng_state()}, os.path.join(d, "trainer_state.pt"))
        with open(os.path.join(d, "adapter_model.safetensors"), "rb") as weights:
            digest = hashlib.file_digest(weights, "sha256").hexdigest()
        with open(os.path.join(d, "protocol.json"), "w") as stream:
            json.dump(dict(protocol=PROTOCOL, batch=b, total=total_batches, sha256=digest,
                           max_new=args.max_new, max_prompt=args.max_prompt, max_context=args.max_context), stream)
        return d

    def load_lora(path, name):
        for ep, payload in (("/v1/unload_lora_adapter", {"lora_name": "cur"}),
                            ("/v1/load_lora_adapter", {"lora_name": name, "lora_path": path})):
            try:
                post(f"http://127.0.0.1:{args.port}{ep}", payload, timeout=180)
            except urllib.error.HTTPError as exc:
                if "unload" not in ep or exc.code != 404: raise

    for b in range(start_batch, nb):
        t0 = time.time()
        idx = perm[b * args.batch_prompts:(b + 1) * args.batch_prompts]
        rows = df.iloc[idx].to_dict("records")
        adir = os.path.join(ckpt_dir, "live"); model.save_pretrained(adir); load_lora(adir, "cur")

        for name in set(r['data_source'] for r in rows):
            if name not in retriever_cache:
                retriever_cache[name] = Retriever(name, e5tok, e5, "cuda")
        print("ROLLOUT_START", b+1, "prompts", len(rows), flush=True)
        base_prompts, st = rollouts(post, f"http://127.0.0.1:{args.port}", tok, rows,
            retriever_cache, args.n, args.max_turns, args.max_new, args.max_prompt,
            args.max_context, args.temp)
        # Freeze the sampling policy scores before the first optimizer step.
        metrics = statistics(st)
        metrics['rollout_seconds'] = time.time()-t0
        model.eval()
        with torch.no_grad():
            for trajectory in st:
                for turn in trajectory['turns']:
                    tokens = torch.tensor([turn['prefix_ids'] + turn['ids']], device='cuda')
                    lp, _ = completion_stats(model, tokens, len(turn['ids']))
                    turn['lp'] = lp[0].cpu().tolist()
        model.train()
        metrics['lr'] = opt.param_groups[0]['lr']
        with gzip.open(os.path.join(args.out, f"rollout_{b+1:04d}.json.gz"), "wt") as f:
            json.dump({'states':st,'nodes':[{'dataset':r['data_source'],'node_id':int(r['extra_info']['index'])} for r in rows]},f)
        print("ROLLOUT_DONE", b+1, json.dumps(metrics), flush=True)

        rewards = np.zeros((len(rows), args.n), dtype=np.float32)
        for i in range(len(rows)):
            for j in range(args.n):
                s = st[i * args.n + j]
                gen = "".join(t["text"] for t in s["turns"])
                # reward must come from the generated answer only: if the model never emitted an
                # <answer>, the qa_em parser would otherwise fall back to the example in the prompt
                if s["prediction"] is None:
                    rewards[i, j] = 0.0
                else:
                    rewards[i, j] = float(compute_score_em(base_prompts[i] + gen,
                                                           rows[i]["reward_model"]["ground_truth"]))
        adv = advantages(rewards)
        metrics['nonzero_adv_fraction'] = float((adv != 0).mean())
        nmini = math.ceil(len(rows) / args.mini_prompts)
        for m in range(nmini):
            opt.zero_grad(set_to_none=True)
            lo=m*args.mini_prompts; hi=min((m+1)*args.mini_prompts,len(rows))
            weights = iter(denominators(st[lo*args.n:hi*args.n]))
            for i in range(lo,hi):
                for j in range(args.n):
                    s = st[i * args.n + j]
                    denom = next(weights)
                    for t in s["turns"]:
                        tid = t["ids"]
                        if not tid:
                            continue
                        pid = t["prefix_ids"]
                        ids_t = torch.tensor([pid + tid], device="cuda")
                        with torch.no_grad(), model.disable_adapter():
                            ref_lp, _ = completion_stats(model, ids_t, len(tid))
                        new_lp, entropy = completion_stats(model, ids_t, len(tid), entropy=True)
                        if len(t['lp']) != len(tid): raise ValueError('old logprob/token mismatch')
                        old_t = torch.tensor(t['lp'], device='cuda', dtype=torch.float32)
                        loss = token_loss(new_lp, old_t, ref_lp, entropy, float(adv[i,j]),
                                          args.clip, args.kl).sum() / denom
                        if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
                        loss.backward()
                        del loss, entropy, old_t, new_lp, ref_lp, ids_t
            grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True)
            print("UPDATE", b+1, m+1, "grad_norm", float(grad_norm), "peak_GiB", torch.cuda.max_memory_allocated()/2**30, flush=True)
            opt.step()
        scheduler.step()
        metrics.update(batch=b+1, reward=float(rewards.mean()), seconds=time.time()-t0)
        with open(os.path.join(args.out, 'metrics.jsonl'), 'a') as f: f.write(json.dumps(metrics)+'\n')
        if True:
            print("batch %d/%d reward %.3f acc %.3f time %.0fs" %
                  (b + 1, nb, rewards.mean(), (rewards >= 1.0).mean(), time.time() - t0), flush=True)
        if b == 0 or (b + 1) % args.save_every == 0:
            print("SAVED", save_ckpt(b + 1, "step%04d" % (b + 1)), flush=True)
    if nb == total_batches:
        print("SEARCH_GRPO_DONE", save_ckpt(nb, "final"), flush=True)
    else:
        save_ckpt(nb, f"step{nb:04d}")
    cleanup()


if __name__ == "__main__":
    main()
