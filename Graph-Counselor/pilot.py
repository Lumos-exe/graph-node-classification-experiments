"""Time only the first five training nodes per dataset. No test predictions."""
import time
import torch
from common import BASE, NAMES, Store, classes, splits, write
from counselor import Tools, solve
from model import Model


def main():
    work = BASE / 'counselor-timing'
    work.mkdir(parents=True, exist_ok=True)
    store = Store(work)
    model, tools = Model(), Tools()
    for name in NAMES:
        train, test, _ = splits(name)
        assert len(set(train[:5])) == 5 and not set(train[:5]).intersection(test)
        done = store.ids(name, 'train_timing')
        if done == set(train[:5]):
            continue
        tools.load(name)
        options = classes(name)
        for node in train[:5]:
            if node in done:
                continue
            torch.manual_seed(43 + node)
            start = time.monotonic()
            row = solve(model, tools, name, node, options)
            row['seconds'] = time.monotonic() - start
            store.put(name, node, 'train_timing', row)
            print(name, node, row['seconds'], row['interactions'], row['repeated_reads'], flush=True)
        del tools.graph
    rows = [v for n in NAMES for _, v in store.rows(n, 'train_timing')]
    assert len(rows) == 25
    write(work / 'summary.json', dict(nodes=len(rows), seconds=sum(r['seconds'] for r in rows),
                                       reads=sum(len(t.get('reads', [])) for r in rows for t in r['trace']),
                                       repeats=sum(r['repeated_reads'] for r in rows)))


if __name__ == '__main__':
    main()
