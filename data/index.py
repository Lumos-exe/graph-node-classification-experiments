import json, os, sys, time
import numpy as np, torch, faiss
from transformers import AutoTokenizer, AutoModel

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = f"{W}/models/e5-base-v2"
NAMES = ["amazon-computers", "amazon-photo", "ogbn-products", "ogbn-arxiv", "pubmed"]
dev = torch.device("cuda")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev).eval()


def embed(texts, batch=256):
    outs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            chunk = ["passage: " + t[:2000] for t in texts[i:i + batch]]
            enc = tok(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            pooled = torch.nn.functional.normalize(pooled.float(), dim=1)
            outs.append(pooled.cpu().numpy())
    return np.concatenate(outs, 0)


for name in NAMES:
    t0 = time.time()
    rows = [json.loads(l) for l in open(f"{W}/datasets/search_r1/{name}/corpus.jsonl")]
    emb = embed([r["contents"] for r in rows])
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb.astype(np.float32))
    out = f"{W}/datasets/search_r1/{name}/e5_Flat.index"
    faiss.write_index(index, out)
    os.makedirs(f"{W}/vectors",exist_ok=True)
    np.save(f"{W}/vectors/{name}.npy",emb.astype(np.float32))
    print(name, "n", len(rows), "dim", emb.shape[1], "size", round(os.path.getsize(out)/1e6, 1), "MB", round(time.time()-t0, 1), "s", flush=True)
print("INDEX_DONE")
