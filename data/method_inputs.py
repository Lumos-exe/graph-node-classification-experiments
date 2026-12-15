#!/usr/bin/env python3
"""Emit method-specific data files: TRN .pt tags and Search-R1 parquet."""
import json, numpy as np, torch, pandas as pd
from pathlib import Path

W = Path(__file__).resolve().parents[1]
D = W / "datasets"
SPL = W / "data/new-splits"
NAMES = ["amazon-computers", "amazon-photo", "ogbn-products", "ogbn-arxiv", "pubmed"]


def read_common(name):
    texts, labels = [], []
    for line in (D / "common" / name / "nodes.jsonl").open():
        r = json.loads(line)
        texts.append(r["text"]); labels.append(r["label_id"])
    label_names = json.loads((D / "common" / name / "label_names.json").read_text())
    edges = np.load(D / "common" / name / "edges.npy")
    meta = json.loads((D / "common" / name / "meta.json").read_text())
    return texts, labels, label_names, edges, meta


def build_trn_edge_index(edges, num_nodes):
    """Store both directions of every non-loop pair for sampling and SGC."""
    ei = torch.as_tensor(edges, dtype=torch.long)
    if ei.ndim != 2 or ei.shape[0] != 2 or num_nodes <= 0:
        raise ValueError("Expected edge_index with shape [2, E] and a positive node count")
    if ei.numel() and (ei.min() < 0 or ei.max() >= num_nodes):
        raise ValueError("TRN edge endpoint outside node range")
    u, v = ei[:, ei[0] != ei[1]]
    keys = torch.unique(torch.cat((u * num_nodes + v, v * num_nodes + u)), sorted=True)
    result = torch.stack((keys // num_nodes, keys % num_nodes))
    if not torch.equal(keys, (result[1] * num_nodes + result[0]).sort().values):
        raise ValueError("TRN edge_index is missing reverse edges")
    return result


def build_trn_tags():
    # ---------- TRN tags ----------
    out = D / "trn" / "tags"; out.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        texts, labels, label_names, edges, _ = read_common(name)
        N = len(labels)
        split = json.loads((SPL / f"{name}.json").read_text())
        ei = build_trn_edge_index(edges, N)
        y = torch.tensor(labels, dtype=torch.long)
        tm = torch.zeros(N, dtype=torch.bool); tm[torch.tensor(split["train_ids"])] = True
        te = torch.zeros(N, dtype=torch.bool); te[torch.tensor(split["test_ids"])] = True
        vm = torch.zeros(N, dtype=torch.bool)
        tag = dict(x=None, edge_index=ei, y=y, raw_texts=texts, label_name=label_names,
                   train_mask=tm, val_mask=vm, test_mask=te)
        torch.save(tag, out / f"{name}.pt")
        print("trn", name, "N", N, "E", ei.size(1), "train", int(tm.sum()), "test", int(te.sum()))


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--trn-only", action="store_true")
    args = parser.parse_args()
    build_trn_tags()
    if args.trn_only:
        return
    # ---------- Search-R1 parquet ----------
    for split_name in ("train", "test"):
        (D / "search_r1" / split_name).mkdir(parents=True, exist_ok=True)
        frames = []
        for name in NAMES:
            rows = [json.loads(l) for l in (D / "search_r1" / name / f"{split_name}.jsonl").open()]
            recs = []
            for r in rows:
                recs.append({
                    "data_source": name,
                    "prompt": [{"role": "user", "content": r["question"]}],
                    "reward_model": {"style": "rule", "ground_truth": {"target": [r["answer"]]}},
                    "extra_info": {"split": split_name, "index": int(r["node_id"]), "dataset": name},
                })
            df = pd.DataFrame(recs)
            df.to_parquet(D / "search_r1" / split_name / f"{name}.parquet")
            frames.append(df)
            print("search_r1", split_name, name, len(df))
        pd.concat(frames, ignore_index=True).to_parquet(D / "search_r1" / split_name / "all.parquet")
        print("search_r1", split_name, "all", sum(len(f) for f in frames))

    # ---------- verify ----------
    t = torch.load(D / "trn" / "tags" / "pubmed.pt", weights_only=False)
    print("verify tag keys", sorted(t.keys()), t["edge_index"].shape, t["y"].shape, len(t["raw_texts"]))
    df = pd.read_parquet(D / "search_r1" / "test" / "all.parquet")
    print("verify parquet", df.shape, list(df.columns))
    print("BUILD2_DONE")


if __name__ == "__main__":
    main()
