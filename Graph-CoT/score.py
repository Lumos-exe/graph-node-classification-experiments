"""Aggregate complete, disjoint Graph-CoT test predictions."""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / 'runs/graph_cot_steps'
if json.loads((out / 'protocol.json').read_text())['split'] != 'test':
    raise ValueError('Expected test predictions')
summary = {}
for name in ('amazon-computers', 'amazon-photo', 'ogbn-products', 'ogbn-arxiv', 'pubmed'):
    ids = set(json.loads((root / 'data/new-splits' / f'{name}.json').read_text())['test_ids'])
    seen = set()
    correct = 0
    with (out / f'pred_{name}.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            node = row['node_id']
            if row['dataset'] != name or node in seen or node not in ids:
                raise ValueError(f'Unexpected or duplicate {name} node {node}')
            seen.add(node)
            correct += int(row['pred'] == row['gold'])
    if seen != ids or len(ids) != 5000:
        raise ValueError(f'Incomplete {name} test coverage')
    summary[name] = dict(n=len(ids), correct=correct, accuracy=correct / len(ids))
    print(name, summary[name])
total = sum(r['correct'] for r in summary.values())
result = dict(summary=summary, overall_correct=total, overall_n=25000, overall_accuracy=total/25000)
(out / 'accuracy.json').write_text(json.dumps(result, indent=2))
print('TOTAL', total, '/ 25000', total/25000)
