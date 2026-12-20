#!/usr/bin/env python3
"""Graph-CoT (official GraphAgent flow) adapted to Qwen3.5 via vLLM.

Keeps: Thought/Action/Observation loop, tools RetrieveNode/NodeFeature/NodeDegree/NeighbourCheck/Finish,
max_steps=10 (run script value), few-shot demonstrations from training nodes.
"""
import json, time, argparse
from agent import solve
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
Question: {question} Return the exact candidate category using Finish[category]. {scratchpad}"""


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
        return int(I[0][0]) if len(I[0]) and I[0][0] >= 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(NAMES))
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--out", default=str(W / "runs/graph_cot_steps"))
    ap.add_argument("--max-new", type=int, default=2048)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    config = dict(split=args.split, steps=args.max_steps, max_new=args.max_new,
                  thinking=False, context_stop=10000, separate_actions=True)
    marker = out / 'protocol.json'
    if marker.exists():
        if json.loads(marker.read_text()) != config:
            raise ValueError('Choose a new directory for changed Graph-CoT settings')
    elif any(out.glob('pred_*.jsonl')):
        raise ValueError('Existing predictions have no protocol metadata')
    else:
        marker.write_text(json.dumps(config))

    tok = AutoTokenizer.from_pretrained(str(W / "models/Qwen3.5-4B"))
    llm = LLM(model=str(W / "models/Qwen3.5-4B"), dtype="bfloat16", max_model_len=32768,
              gpu_memory_utilization=0.84, enforce_eager=True,
              limit_mm_per_prompt={"image": 0, "video": 0}, disable_log_stats=True)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new, stop=["\n"])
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
                node = json.loads(_line)["node_id"]
                if node in _done:
                    raise ValueError('Duplicate saved prediction')
                _done.add(node)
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

        def template(question, scratch):
            return GRAPHAGENT_INSTRUCTION.format(examples=examples, graph_definition=gdef,
                                                 question=question, scratchpad=scratch)

        def generate(prompts):
            inputs = []
            for prompt in prompts:
                # Continue the assistant turn immediately after the role prefix.
                prefix, role = prompt.rsplit('\n', 1)
                chat = tok.apply_chat_template(
                    [{"role": "system", "content": "You are a helpful AI bot."},
                     {"role": "user", "content": prefix}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
                inputs.append(chat + role)
            outputs = llm.generate(inputs, sp, use_tqdm=False)
            return [(o.outputs[0].text.strip(), o.outputs[0].finish_reason) for o in outputs]

        states = solve([r['question'] for r in rows], graph, retriever, template,
                       lambda p: len(tok.encode(p, add_special_tokens=False)), generate, args.max_steps)
        preds = []
        for r, st in zip(rows, states):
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
                          "pred": pred_c, "raw": (st["answer"] or "")[:200], "scratch": st["scratch"],
                          "steps": st["steps"], "stop": st["stop"], "trace": st["trace"], "correct": bool(pred_c == r["answer"])})
        with open(out / ("pred_" + name + ".jsonl"), "a") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        c = sum(p["correct"] for p in preds)
        summary[name] = {"n": len(preds), "correct": c, "accuracy": (c / len(preds) if preds else 0.0)}
        print("%s: %d/%d = %.4f (%.0fs)" % (name, c, len(preds), (c / len(preds) if preds else 0.0), time.time() - t0), flush=True)
if __name__ == "__main__":
    main()
