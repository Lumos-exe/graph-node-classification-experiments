import json
from pathlib import Path
from runner import Dataset,NAMES,ROOT,dump
summary={}
for name in NAMES:
    data=Dataset(name)
    all_rows={}
    for shard in range(2):
        for part in sorted((ROOT/f'worker{shard}'/name).glob('*.json')):
            for row in json.loads(part.read_text()):
                node=row['node_id']
                assert node not in all_rows and row['dataset']==name and row['gold']==data.gold[node]
                assert row['correct']==(row['pred']==row['gold'])
                all_rows[node]=row
    assert len(all_rows)==5000 and set(all_rows)==set(data.ids)
    correct=sum(r['correct'] for r in all_rows.values())
    summary[name]=dict(correct=correct,n=5000,accuracy=correct/5000)
    out=ROOT/f'pred_{name}.jsonl'
    tmp=out.with_suffix('.writing')
    with tmp.open('w') as f:
        for i in data.ids:f.write(json.dumps(all_rows[i],ensure_ascii=False)+'\n')
    tmp.replace(out)
total=sum(x['correct'] for x in summary.values())
dump(ROOT/'accuracy.json',dict(summary=summary,overall_correct=total,overall_n=25000,overall_accuracy=total/25000))
