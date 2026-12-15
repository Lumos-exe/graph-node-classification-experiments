"""Check split digests, bidirectional TRN inputs and training records."""
import hashlib
import json
from pathlib import Path
import sys
import random
ROOT=Path(__file__).resolve().parents[1]
EXPECTED={'amazon-computers': 'e59c8bb43464f556d0b0a02b7df1478189f74465ae1f9e228d764490263f5eff', 'amazon-photo': '2ce5bc840a5bab3863476b47bc74584600bd54f3b524919f65bfb44a1c3eeac8', 'ogbn-products': 'ae0f655946bd11c6a36a4be90bcc034ec7581379146bb89d98099a1c0968477e', 'ogbn-arxiv': '1498d14af6e7741f7d8f782d66729baf15f2918fff7e558c42f6b968dfdfe679', 'pubmed': '61fc004491900d81e0178ad8e16d4c3b343f7c3da2dcb2abd88adcdab297c924'}
COUNTS=[87229,48362,54025,169343,19717]
def check_splits(on_disk):
    for (name,digest),count in zip(EXPECTED.items(),COUNTS,strict=True):
        size=count//100
        ids=random.Random(f'graph-r1|{name}|43').sample(range(count),size+5000)
        obj=dict(dataset=name,seed=43,node_count=count,id_format='zero_based_raw_row',
                 train_ids=ids[:size],test_ids=ids[size:])
        raw=(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n').encode()
        if on_disk:
            assert raw==(ROOT/'data/new-splits'/f'{name}.json').read_bytes(),name
        assert hashlib.sha256(raw).hexdigest()==digest,name
    print('Split hashes OK: 3785 train, 25000 test')

def check_prompts():
    import math
    import numpy as np
    import pandas as pd
    from datasets import load_from_disk
    sys.path.insert(0, str(ROOT/'TRN-R1-Zero'))
    from trn_r1_zero.prompts import build_training_dataset as builder

    base = ROOT/'datasets/trn'
    data = load_from_disk(str(base/'prompts_aug1/multi_train_nei3_prompts'))['train']
    parquet = pd.read_parquet(base/'verl_aug1/train.parquet')
    assert len(data) == len(parquet) == 3785
    pos = 0
    rows = []
    for name, n in zip(EXPECTED, COUNTS, strict=True):
        source = ROOT/'datasets/common'/name
        tag = builder.load_tag(str(base/'tags'/f'{name}.pt'))
        split = json.loads((ROOT/'data/new-splits'/f'{name}.json').read_text())
        assert builder.mask_to_indices(tag.train_mask) == sorted(split['train_ids'])
        assert builder.mask_to_indices(tag.test_mask) == sorted(split['test_ids'])
        assert not builder.mask_to_indices(tag.val_mask)
        assert tag.label_name == json.loads((source/'label_names.json').read_text())
        assert len(tag.y) == len(tag.raw_texts) == n
        u, v = np.load(source/'edges.npy').astype(np.int64)
        edges = np.union1d(u*n+v, v*n+u)
        edges = edges[edges//n != edges%n]
        a, b = tag.edge_index.numpy()
        assert np.array_equal(a*n+b, edges), (name, 'TRN graph mismatch')
        offsets = np.searchsorted(a, np.arange(n+1))
        rng = np.random.default_rng(1024)
        count = 0
        for node in sorted(split['train_ids']):
            adj = b[offsets[node]:offsets[node+1]]
            k = min(3, len(adj))
            ids = adj[rng.choice(len(adj), size=k, replace=False)].tolist() if k else []
            expected = builder.build_one_problem(name, node, tag.raw_texts, ids,
                builder.RELATIONS[name], builder.NODE_TYPES[name],
                builder.format_labels(tag.label_name), len(tag.label_name))
            x, y = data[pos], parquet.iloc[pos]
            assert (x['dataset_name'], x['idx'], x['split']) == (name, node, 'train')
            assert x['solution'] == str(int(tag.y[node])) == y['reward_model']['ground_truth']
            assert x['problem'] == expected == y['prompt'][1]['content'], (name, node)
            assert x['system_prompt'] == builder.SYSTEMS['simple'] == y['prompt'][0]['content']
            for field in ('hardness_score', 'hardness_raw_gain', 'hardness_abs_gain'):
                assert math.isfinite(x[field]) and x[field] == y['extra_info'][field]
            assert x['hardness_score'] == max(0., x['hardness_raw_gain'])
            assert x['hardness_abs_gain'] == abs(x['hardness_raw_gain'])
            count += int(x['hardness_score'] > 0)
            rows.append([name, node, expected])
            pos += 1
        assert count > 0
        print('TRN checked', name, 'edges', len(a), 'positive gains', count)
        del tag
    assert pos == len(data)
    digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
    print('TRN training prompts OK: 3785/3785', digest)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not disable assertions.')
    check_splits('--files' in sys.argv)
    if '--prompts' in sys.argv:check_prompts()
