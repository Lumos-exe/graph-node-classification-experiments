"""Compare split IDs and TRN training prompts against the server digests."""
import hashlib
import json
from pathlib import Path
import sys
import random
ROOT=Path(__file__).resolve().parents[1]
EXPECTED={'amazon-computers': 'e59c8bb43464f556d0b0a02b7df1478189f74465ae1f9e228d764490263f5eff', 'amazon-photo': '2ce5bc840a5bab3863476b47bc74584600bd54f3b524919f65bfb44a1c3eeac8', 'ogbn-products': 'ae0f655946bd11c6a36a4be90bcc034ec7581379146bb89d98099a1c0968477e', 'ogbn-arxiv': '1498d14af6e7741f7d8f782d66729baf15f2918fff7e558c42f6b968dfdfe679', 'pubmed': '61fc004491900d81e0178ad8e16d4c3b343f7c3da2dcb2abd88adcdab297c924'}
COUNTS=[87229,48362,54025,169343,19717]
PROMPTS='e5041cabe5b0d67f44e3078b493bc73a8291780c882aa94767fc77ce4d9c7c40'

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
    from datasets import load_from_disk
    data=load_from_disk(str(ROOT/'datasets/trn/prompts_aug1/multi_train_nei3_prompts'))['train']
    rows=[[r['dataset_name'],r['idx'],r['problem']] for r in data]
    assert len(rows)==3785 and hashlib.sha256(json.dumps(rows,ensure_ascii=False).encode()).hexdigest()==PROMPTS
    print('TRN training prompts OK: 3785/3785')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not disable assertions.')
    check_splits('--files' in sys.argv)
    if '--prompts' in sys.argv:check_prompts()
