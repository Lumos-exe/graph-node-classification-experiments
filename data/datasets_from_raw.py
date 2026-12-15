#!/usr/bin/env python3
"""Build canonical per-dataset node/label/edge tables and per-method inputs.

Outputs (under $W/datasets):
  common/<name>/{nodes.jsonl,label_names.json,meta.json,edges.npy}
  search_r1/<name>/{corpus.jsonl,train.jsonl,test.jsonl}
  graph_cot/<name>/{graph.json,data.json,fewshot.json}
"""
import json, gzip, csv, tarfile, re
from pathlib import Path
import numpy as np

W = Path(__file__).resolve().parents[1]
RAW = W / "data/data_raw"
REF = W / "data/reference/ogbn_arxiv_titleabs.tsv.gz"
OUT = W / "datasets"
SPL = W / "data/new-splits"
NAMES = ["amazon-computers", "amazon-photo", "ogbn-products", "ogbn-arxiv", "pubmed"]


def zipped_csv(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        yield from csv.reader(f)


def load_amazon(name):
    base = RAW / name
    labels = json.loads((base / "category.json").read_text())
    records = json.loads((base / "node_texts.json").read_text())
    texts = [(r.get("summary") or r.get("original") or "").strip() for r in records]
    hops = json.loads((base / "first_hop_indices.json").read_text())
    classes = sorted(set(labels))
    cid = {c: i for i, c in enumerate(classes)}
    y = [cid[c] for c in labels]
    edges = set()
    for u, ns in enumerate(hops):
        for v in ns:
            if u != v:
                edges.add((min(u, v), max(u, v)))
    return dict(name=name, classes=classes, y=y, texts=texts, edges=sorted(edges), directed=False)


def load_arxiv():
    base = RAW / "ogbn_arxiv"
    rows = list(zipped_csv(base / "mapping/labelidx2arxivcategeory.csv.gz"))[1:]
    idx2name = {int(r[0]): r[1].strip().replace("arxiv ", "").replace(" ", ".") for r in rows}
    classes = [idx2name[i] for i in range(len(idx2name))]
    y = [int(r[0]) for r in zipped_csv(base / "raw/node-label.csv.gz")]
    index = list(zipped_csv(base / "mapping/nodeidx2paperid.csv.gz"))[1:]
    paper2node = {paper: int(node) for node, paper in index}
    texts = [""] * len(y)
    with tarfile.open(REF, "r:gz") as tf:
        with tf.extractfile("titleabs.tsv") as src:
            for line in src:
                f = line.decode("utf-8", errors="replace").rstrip("\n").split("\t", 2)
                if len(f) == 3 and f[0] in paper2node:
                    texts[paper2node[f[0]]] = (f[1] + ". " + f[2]).strip()
    edges = []
    for r in zipped_csv(base / "raw/edge.csv.gz"):
        a, b = int(r[0]), int(r[1])
        if a != b:
            edges.append((a, b))
    return dict(name="ogbn-arxiv", classes=classes, y=y, texts=texts, edges=edges, directed=True)


def load_pubmed():
    base = RAW / "PubMed_orig"
    classes = ["Experimental diabetes", "Type 1 diabetes", "Type 2 diabetes"]
    cmap = {"1": 0, "2": 1, "3": 2}
    papers, y = [], []
    for line in (base / "data/Pubmed-Diabetes.NODE.paper.tab").read_text().splitlines():
        fields = line.split("\t")
        if fields[0].isdigit():
            papers.append(fields[0])
            lab = next(p.split("=", 1)[1] for p in fields[1:] if p.startswith("label="))
            y.append(cmap[lab])
    nodes = {p: i for i, p in enumerate(papers)}
    abstracts = {str(r["PMID"]): r for r in json.loads((base / "pubmed.json").read_text()) if r.get("PMID")}
    texts = []
    for p in papers:
        rec = abstracts.get(p, {})
        texts.append(" ".join(str(rec.get(k) or "") for k in ("TI", "AB")).strip())
    edges = []
    for line in (base / "data/Pubmed-Diabetes.DIRECTED.cites.tab").read_text(errors="replace").splitlines():
        cit = re.findall(r"paper:(\d+)", line)
        if len(cit) == 2 and cit[0] in nodes and cit[1] in nodes:
            a, b = nodes[cit[0]], nodes[cit[1]]
            if a != b:
                edges.append((a, b))
    return dict(name="pubmed", classes=classes, y=y, texts=texts, edges=edges, directed=True)


def sop(x, n):
    x = " ".join(str(x).split())
    return x if len(x) <= n else x[: n - 1].rstrip() + "…"


def main():
    data = {}
    for n in ["amazon-computers", "amazon-photo", "ogbn-products"]:
        data[n] = load_amazon(n); print("loaded", n, len(data[n]["y"]))
    data["ogbn-arxiv"] = load_arxiv(); print("loaded arxiv", len(data["ogbn-arxiv"]["y"]))
    data["pubmed"] = load_pubmed(); print("loaded pubmed", len(data["pubmed"]["y"]))

    (OUT / "common").mkdir(parents=True, exist_ok=True)
    for n in NAMES:
        d = data[n]
        split = json.loads((SPL / f"{n}.json").read_text())
        assert split["node_count"] == len(d["y"]), (n, split["node_count"], len(d["y"]))
        node_dir = OUT / "common" / n
        node_dir.mkdir(parents=True, exist_ok=True)
        with open(node_dir / "nodes.jsonl", "w") as f:
            for i, (t, lab) in enumerate(zip(d["texts"], d["y"])):
                f.write(json.dumps({"node_id": i, "text": t, "label_id": int(lab),
                                    "label_name": d["classes"][lab]}, ensure_ascii=False) + "\n")
        (node_dir / "label_names.json").write_text(json.dumps(d["classes"], ensure_ascii=False, indent=1))
        np.save(node_dir / "edges.npy", np.asarray(d["edges"], dtype=np.int32).T)
        missing = [i for i, t in enumerate(d["texts"]) if not t]
        meta = {"dataset": n, "num_nodes": len(d["y"]), "num_classes": len(d["classes"]),
                "num_edges": len(d["edges"]), "directed": d["directed"],
                "missing_text": len(missing), "missing_text_ids": missing[:20],
                "train": len(split["train_ids"]), "test": len(split["test_ids"]), "seed": split["seed"]}
        (node_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        print("common", n, meta["num_nodes"], meta["num_edges"], "missing_text", meta["missing_text"])

    # ---------- search_r1 ----------
    for n in NAMES:
        d = data[n]
        cls = d["classes"]
        ddir = OUT / "search_r1" / n
        ddir.mkdir(parents=True, exist_ok=True)
        with open(ddir / "corpus.jsonl", "w") as f:
            for i, t in enumerate(d["texts"]):
                f.write(json.dumps({"id": str(i), "contents": t or "(text unavailable)"}, ensure_ascii=False) + "\n")
        split = json.loads((SPL / f"{n}.json").read_text())
        prefix = (
            "Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new information. "
            "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. "
            "You can search as many times as your want. If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. "
            "For example, <answer> cs.CV </answer>. Question: ")
        for split_name, ids in (("train", split["train_ids"]), ("test", split["test_ids"])):
            with open(ddir / f"{split_name}.jsonl", "w") as f:
                for i in ids:
                    q = ("Which category does the following text-attributed graph node belong to? "
                         f"Node text: {sop(d['texts'][i], 1500) or '(text unavailable)'} "
                         "Candidate categories: " + json.dumps(cls, ensure_ascii=False) + ". "
                         "Answer with exactly one category name from the list.")
                    f.write(json.dumps({"dataset": n, "node_id": int(i), "question": prefix + q,
                                        "answer": cls[d["y"][i]]}, ensure_ascii=False) + "\n")
        print("search_r1", n)

    # ---------- graph_cot ----------
    for n in NAMES:
        d = data[n]
        cls = d["classes"]
        gdir = OUT / "graph_cot" / n
        gdir.mkdir(parents=True, exist_ok=True)
        adj = [set() for _ in range(len(d["y"]))]
        for a, b in d["edges"]:
            adj[a].add(b); adj[b].add(a)
        graph = {}
        for i, t in enumerate(d["texts"]):
            graph[str(i)] = {"features": {"text": t or "(text unavailable)"},
                             "neighbors": {"connected": sorted(adj[i])}}
        (gdir / "graph.json").write_text(json.dumps(graph, ensure_ascii=False))
        split = json.loads((SPL / f"{n}.json").read_text())
        gdef = (f"Graph has {len(d['y'])} nodes of a single type; every node has feature 'text'; "
                "edges are undirected 'connected' edges; node ids are integers 0..N-1.")
        rows = []
        for split_name, ids in (("train", split["train_ids"]), ("test", split["test_ids"])):
            for i in ids:
                question = ("What is the category of node " + str(int(i)) + "? "
                            "Choose exactly one from: " + json.dumps(cls, ensure_ascii=False) +
                            ". Use the graph tools to inspect the node's text and its neighbours, then Finish with the category name.")
                rows.append({"qid": f"{n}-{split_name}-{int(i)}", "split": split_name, "node_id": int(i),
                             "question": question, "answer": cls[d["y"][i]]})
        with open(gdir / "data.json", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (gdir / "graph_definition.txt").write_text(gdef)
        few = [r for r in rows if r["split"] == "train"][:3]
        (gdir / "fewshot.json").write_text(json.dumps(few, ensure_ascii=False, indent=1))
        print("graph_cot", n, len(rows))

    print("BUILD_DONE")


if __name__ == "__main__":
    main()
