#!/usr/bin/env python3
"""Graph-CoT (official GraphAgent flow) adapted to Qwen3.5 via vLLM.

Keeps: Thought/Action/Observation loop, tools RetrieveNode/NodeFeature/NodeDegree/NeighbourCheck/Finish,
max_steps=10 (run script value), few-shot demonstrations from training nodes.
"""
import json, os, re, sys, time, argparse
from pathlib import Path
import numpy as np, torch, faiss
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer, AutoModel

W = Path(__file__).resolve().parents[1]
NAMES = ["amazon-computers", "amazon-photo", "ogbn-products", "ogbn-arxiv", "pubmed"]

GRAPHAGENT_INSTRUCTION = """Solve a question answering task with interleaving Thought, Interaction with Graph, Feedback from Graph steps. In Thought step, you can think about what further information is needed, and In Interaction step, you can get feedback from graphs with four functions: 
(1) RetrieveNode[keyword], which retrieves the related node from the graph according to the corresponding query.
(2) NodeFeature[Node, feature], which returns the detailed attribute information of Node regarding the given "feature" key.
(3) NodeDegree[Node, neighbor_type], which calculates the number of "neighbor_type" neighbors of the node Node in the graph.
(4) NeighbourCheck[Node, neighbor_type], which lists the "neighbor_type" neighbours of the node Node in the graph and returns them.
You may take as many steps as necessary.
Here are some examples:
{examples}
(END OF EXAMPLES)
Definition of the graph: {graph_definition}
Question: {question} Please answer by providing node main feature (e.g., names) rather than node IDs. {scratchpad}"""


class Retriever:
    def __init__(self, index_path, corpus, tok, model, dev):
        self.index = faiss.read_index(str(index_path))
        self.corpus = corpus
        self.tok, self.model, self.dev = tok, model, dev

    @torch.no_grad()
    def search(self, query, k=1):
        enc = self.tok(["query: " + query], return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.dev)
        h = self.model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        e = torch.nn.functional.normalize(((h * m).sum(1) / m.sum(1)).float(), dim=1).cpu().numpy()
        D, I = self.index.search(e, k)
        return int(I[0][0]) if len(I[0]) else None


def parse_action(text):
    m = re.search(r"Action\s*\d*\s*:\s*(.+)", text)
    if not m:
        return None, None
    act = m.group(1).strip().split("\n")[0]
    mm = re.match(r"^(\w+)\[(.*)\]$", act)
    if not mm:
        return None, act
    return mm.group(1), mm.group(2)


def tool_call(action, arg, graph, retriever):
    try:
        if action == "Finish":
            return "finished", arg
        if action == "RetrieveNode":
            nid = retriever.search(arg.strip().strip('"').strip("'"), 1)
            if nid is None:
                return "obs", "There is no information that can be matched in the database."
            return "obs", "The ID of this retrieval target node is %d." % nid
        parts = [p.strip().strip('"').strip("'") for p in arg.split(",")]
        nid = parts[0]
        if nid not in graph:
            return "obs", "The node does not exist in the graph."
        node = graph[nid]
        if action == "NodeFeature":
            feat = parts[1] if len(parts) > 1 else "text"
            return "obs", "The %s feature of %s are: %s" % (feat, nid, node["features"].get(feat, "N/A"))
        if action == "NeighbourCheck":
            ntype = parts[1] if len(parts) > 1 else "connected"
            return "obs", "The %s neighbors of %s are: %s" % (ntype, nid, node["neighbors"].get(ntype, []))
        if action == "NodeDegree":
            ntype = parts[1] if len(parts) > 1 else "connected"
            return "obs", "The %s neighbor node degree of %s are: %d" % (ntype, nid, len(node["neighbors"].get(ntype, [])))
        return "obs", "Invalid Action. Valid Actions are RetrieveNode[<Content>] NeighbourCheck[<Node>] NodeFeature[<Node>] and Finish[<answer>]."
    except Exception as e:
        return "obs", "There is something wrong with the arguments: %s" % e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(NAMES))
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--out", default=str(W / "runs/graph_cot"))
    ap.add_argument("--max-new", type=int, default=160)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(W / "models/Qwen3.5-4B"))
    llm = LLM(model=str(W / "models/Qwen3.5-4B"), dtype="bfloat16", max_model_len=32768,
              gpu_memory_utilization=0.84, enforce_eager=True,
              limit_mm_per_prompt={"image": 0, "video": 0}, disable_log_stats=True)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new, stop=["\nObservation"])
    dev = torch.device("cuda")
    e5tok = AutoTokenizer.from_pretrained(str(W / "models/e5-base-v2"))
    e5 = AutoModel.from_pretrained(str(W / "models/e5-base-v2"), dtype=torch.bfloat16).to(dev).eval()

    summary = {}
    for name in [d for d in args.datasets.split(",") if d]:
        t0 = time.time()
        ddir = W / "datasets/graph_cot" / name
        graph = json.load(open(ddir / "graph.json"))
        corpus = [json.loads(l)["contents"] for l in open(W / "datasets/search_r1" / name / "corpus.jsonl")]
        retriever = Retriever(W / "datasets/search_r1" / name / "e5_Flat.index", corpus, e5tok, e5, dev)
        gdef = (ddir / "graph_definition.txt").read_text()
        classes = json.loads((W / "datasets/common" / name / "label_names.json").read_text())
        rows = [json.loads(l) for l in open(ddir / "data.json")]
        rows = [r for r in rows if r["split"] == args.split]
        rows = rows[args.offset: args.offset + args.limit] if args.limit > 0 else rows[args.offset:]

        _prev = out / ("pred_" + name + ".jsonl")
        _done = set()
        if _prev.exists():
            for _line in open(_prev):
                try:
                    _done.add(json.loads(_line)["node_id"])
                except Exception:
                    pass
        _before = len(rows)
        rows = [r for r in rows if r["node_id"] not in _done]
        if _before != len(rows):
            print("%s: resume skip %d already-done nodes" % (name, _before - len(rows)), flush=True)
        few = json.loads((ddir / "fewshot.json").read_text())

        # build few-shot demonstrations from training nodes (deterministic, template-based)
        ex = []
        for f in few[:1]:
            nid = str(f["node_id"])
            nd = graph.get(nid, {})
            txt = nd.get("features", {}).get("text", "")[:220]
            nbs = nd.get("neighbors", {}).get("connected", [])[:3]
            ex.append(
                "Thought 1: I should read the target node's text first.\n"
                "Action 1: NodeFeature[%s, text]\nObservation 1: The text feature of %s are: %s\n"
                "Thought 2: I still need structural context, so I will check its neighbours.\n"
                "Action 2: NeighbourCheck[%s, connected]\nObservation 2: The connected neighbors of %s are: %s\n"
                "Thought 3: The text and neighbours point to a category, so I can finish.\n"
                "Action 3: Finish[%s]" % (nid, nid, txt, nid, nid, nbs, f["answer"])
            )
        examples = "\n\n".join(ex)

        # initial prompts
        prompts, states = [], []
        for r in rows:
            prefix = GRAPHAGENT_INSTRUCTION.format(examples=examples, graph_definition=gdef,
                                                   question=r["question"], scratchpad="")
            try:
                p = tok.apply_chat_template([{"role": "system", "content": "You are a helpful AI bot."},
                                             {"role": "user", "content": prefix}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p = tok.apply_chat_template([{"role": "system", "content": "You are a helpful AI bot."},
                                             {"role": "user", "content": prefix}],
                                            tokenize=False, add_generation_prompt=True)
            prompts.append(p); states.append({"row": r, "scratch": "", "done": False, "answer": None})

        preds = []
        active = list(range(len(states)))
        for step in range(1, args.max_steps + 1):
            if not active:
                break
            prompts = []
            for i in active:
                st = states[i]
                prefix = GRAPHAGENT_INSTRUCTION.format(examples=examples, graph_definition=gdef,
                                                       question=st["row"]["question"], scratchpad=(st["scratch"] if len(st["scratch"]) < 12000 else "... [earlier steps omitted] ...\n" + st["scratch"][-11000:]))
                try:
                    p = tok.apply_chat_template([{"role": "system", "content": "You are a helpful AI bot."},
                                                 {"role": "user", "content": prefix}],
                                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    p = tok.apply_chat_template([{"role": "system", "content": "You are a helpful AI bot."},
                                                 {"role": "user", "content": prefix}],
                                                tokenize=False, add_generation_prompt=True)
                prompts.append(p)
            _fit = []
            _budget = 32000 - args.max_new - 256
            for _p in prompts:
                _ids = tok(_p, add_special_tokens=False).input_ids
                if len(_ids) > _budget:
                    _ids = _ids[:2000] + _ids[-(_budget - 2000):]
                    _p = tok.decode(_ids)
                _fit.append(_p)
            prompts = _fit
            outs = llm.generate(prompts, sp)
            nxt = []
            for i, o in zip(active, outs):
                st = states[i]
                gen = o.outputs[0].text.strip()
                st["scratch"] += "\nThought %d: %s" % (step, gen)
                act, arg = parse_action(gen)
                if act is None:
                    st["scratch"] += "\nObservation %d: Invalid Action. Valid Actions are RetrieveNode[<Content>] NeighbourCheck[<Node>] NodeFeature[<Node>] and Finish[<answer>]." % step
                    nxt.append(i); continue
                kind, obs = tool_call(act, arg, graph, retriever)
                if kind == "finished":
                    st["answer"] = obs
                    st["done"] = True
                    continue
                st["scratch"] += "\nObservation %d: %s" % (step, obs)
                nxt.append(i)
            active = nxt

        for st in states:
            r = st["row"]
            pred = st["answer"]
            pred_c = None
            if pred is not None:
                low = {c.lower(): c for c in classes}
                if pred.strip().lower() in low:
                    pred_c = low[pred.strip().lower()]
                else:
                    best, bl = None, 0
                    for c in classes:
                        if c.lower() in pred.lower() and len(c) > bl:
                            best, bl = c, len(c)
                    pred_c = best
            preds.append({"dataset": name, "node_id": r["node_id"], "gold": r["answer"],
                          "pred": pred_c, "raw": (st["answer"] or "")[:200], "scratch": st["scratch"][-400:],
                          "steps": st["scratch"].count("Thought "), "correct": bool(pred_c == r["answer"])})
        with open(out / ("pred_" + name + ".jsonl"), "a") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        c = sum(p["correct"] for p in preds)
        summary[name] = {"n": len(preds), "correct": c, "accuracy": (c / len(preds) if preds else 0.0)}
        print("%s: %d/%d = %.4f (%.0fs)" % (name, c, len(preds), (c / len(preds) if preds else 0.0), time.time() - t0), flush=True)
    n_ok = sum(v["correct"] for v in summary.values()); n = sum(v["n"] for v in summary.values())
    json.dump({"summary": summary, "overall_correct": n_ok, "overall_n": n,
               "overall_accuracy": n_ok / max(1, n)}, open(out / "accuracy.json", "w"), indent=1)
    print("GRAPHCOT_DONE", n_ok, n, round(n_ok / max(1, n), 4), flush=True)


if __name__ == "__main__":
    main()
