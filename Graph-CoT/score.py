import json, glob, sys, os
d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "../runs/graph_cot")
tot_c = tot_n = 0
for f in sorted(glob.glob(os.path.join(d, "pred_*.jsonl"))):
    rows = [json.loads(l) for l in open(f)]
    c = sum(r["correct"] for r in rows)
    tot_c += c; tot_n += len(rows)
    print("%-28s %5d/%5d %.4f" % (os.path.basename(f).replace("pred_", "").replace(".jsonl", ""), c, len(rows), c / len(rows)))
if tot_n:
    print("%-28s %5d/%5d %.4f" % ("TOTAL", tot_c, tot_n, tot_c / tot_n))
