"""Persistent shared OpenIE pool for the two co-located retrieval methods."""
import fcntl
import hashlib
import importlib.metadata
import itertools
import json
import os
import sqlite3
import time
import zlib
from contextlib import closing

from batch_openie import Engine, extract_batch, templates, recover_failed_stage
from common import BASE, NAMES, Store, corpus, read, space, splits, write

POOL = BASE / 'shared-openie'
METHODS = ('hipporag2', 'routerag')


def template_hash():
    return hashlib.sha256(json.dumps(templates(), sort_keys=True).encode()).hexdigest()


def corpus_hash(name):
    digest = hashlib.sha256()
    with corpus(name).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def passage(line, node):
    row = json.loads(line)
    assert int(row['id']) == node
    return f"Node {node}\n{row['contents']}"


def init_pool(batch_size):
    POOL.mkdir(exist_ok=True)
    assert not (POOL/'manifest.json').exists()
    source_counts = {m: 0 for m in METHODS}
    primary = None
    manifest = dict(source_counts=source_counts, prefix_source=primary, batch_size=batch_size,
                    corpus_sha256={n:corpus_hash(n) for n in NAMES}, model='Qwen3.5-4B', dtype='bfloat16',
                    versions={k:importlib.metadata.version(k) for k in ('torch','transformers','vllm')},
                    retry='temperature=0.3 top_p=0.9 top_k=50 seed=first 32 bits of SHA256(rendered prompt)',
                    max_new_tokens=2048, thinking=False, seed=43, templates=template_hash(),
                    engine='vllm', policy='One common extraction per passage')
    write(POOL/'manifest.json',manifest)
    print(manifest,flush=True)


def export_dataset(store,name,total):
    dest = POOL/(name+'.json')
    with (POOL/'export.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not dest.exists():
            temp = dest.with_suffix('.partial')
            with temp.open('w') as out, corpus(name).open() as stream:
                out.write('{"docs":[')
                count = 0
                for node, row in store.rows(name,'openie'):
                    assert node == count and row['passage']==passage(next(stream),node)
                    if node:
                        out.write(',')
                    record = {key:row[key] for key in ('idx','passage','extracted_entities','extracted_triples')}
                    json.dump(record,out,ensure_ascii=False)
                    count += 1
                assert count==total and not stream.readline()
                out.write(']}')
            temp.replace(dest)
        for method in METHODS:
            target = BASE/method/name/'openie_cache.json'
            target.parent.mkdir(exist_ok=True)
            if target.exists():
                assert target.samefile(dest)
            else:
                os.link(dest,target)


def prepare_deferred(store):
    store.conn.execute("""CREATE TABLE IF NOT EXISTS deferred (
        dataset TEXT, node INTEGER, original BLOB NOT NULL, worker TEXT, created REAL,
        review BLOB, resolved REAL, PRIMARY KEY(dataset,node))""")


def encode_row(row):
    return zlib.compress(json.dumps(row,ensure_ascii=False).encode(),3)


def defer(store,name,node,text,result,work):
    entry=dict(result,dataset=name,node=node,passage=text)
    store.conn.execute("INSERT INTO deferred(dataset,node,original,worker,created) VALUES(?,?,?,?,?)",
                       (name,node,encode_row(entry),work.name,time.time()))


def pending_ids(store,name):
    return {i for i, in store.conn.execute(
        "SELECT node FROM deferred WHERE dataset=? AND resolved IS NULL",(name,))}


def save_extraction(store,name,node,text,result):
    row=dict(idx='chunk-'+hashlib.md5(text.encode()).hexdigest(),passage=text,**result)
    store.conn.execute("INSERT INTO records VALUES(?,?,'openie',?)",(name,node,encode_row(row)))


def backfill(store,name,engine,prompts,work,size):
    """One owner per dataset. Only use saved calls with a known recovery."""
    from openie_repair import repair as recover
    with (POOL/(name+'.backfill.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        todo=sorted(pending_ids(store,name))
        for start in range(0,len(todo),size):
            space()
            texts, nodes, saved = [], [], {}
            for node in todo[start:start+size]:
                original, review=store.conn.execute(
                    'SELECT original,review FROM deferred WHERE dataset=? AND node=?',(name,node)).fetchone()
                prior=json.loads(zlib.decompress(review or original))
                text=prior['passage']
                assert prior['node']==node and prior['dataset']==name
                trial=dict(prior)
                if not recover(trial,prior['calls'][-1]['field'],text):
                    continue
                if 'repair_stages' in prior:
                    assert trial['extracted_entities']==prior['extracted_entities']
                saved[len(nodes)]=prior
                nodes.append(node)
                texts.append(text)
            if not nodes:
                continue
            results=extract_batch(engine,texts,prompts,saved,recover=recover)
            with store.conn:
                for node,text,result in zip(nodes,texts,results,strict=True):
                    if 'error' in result:
                        review=encode_row(dict(result,dataset=name,node=node,passage=text))
                        store.conn.execute('UPDATE deferred SET review=? WHERE dataset=? AND node=?',
                                           (review,name,node))
                    else:
                        save_extraction(store,name,node,text,result)
                        store.conn.execute('UPDATE deferred SET resolved=? WHERE dataset=? AND node=?',
                                           (time.time(),name,node))
            print('OPENIE_BACKFILL',name,len(nodes),'remaining',len(pending_ids(store,name)),flush=True)
        left=sorted(pending_ids(store,name))
        write(POOL/(name+'.backfill.json'),dict(dataset=name,worker=work.name,
              remaining=left,at=time.time(),resolved=store.conn.execute(
                  'SELECT count(*) FROM deferred WHERE dataset=? AND resolved IS NOT NULL',(name,)).fetchone()[0]))
        return left


def process_block(store, engine, name, block, prompts, work, total):
    # Recheck after acquiring the block lock; a sibling may have just committed it.
    first, last = block[0][0], block[-1][0]
    existing = {r[0] for r in store.conn.execute(
        "SELECT node FROM records WHERE dataset=? AND part='openie' AND node BETWEEN ? AND ?",
        (name,first,last))}
    held={i for i, in store.conn.execute(
        'SELECT node FROM deferred WHERE dataset=? AND resolved IS NULL AND node BETWEEN ? AND ?',
        (name,first,last))}
    pending = [(node,passage(line,node)) for node,line in block if node not in existing and node not in held]
    if not pending:
        return
    failure = POOL/f'{name}.{first}.failed.json'
    if failure.exists():
        # Legacy marker without a full trace must never get silently skipped.
        return {node for node,_ in pending}
    space()
    started = time.monotonic()
    saved = {}
    replay = POOL/f'{name}.{first}.replay.json'
    if replay.exists():
        prior = {e['node']:e for e in read(replay)['errors']}
        saved = {i:prior[node] for i,(node,_) in enumerate(pending) if node in prior}
        assert all(e['dataset']==name for e in saved.values())
    results = extract_batch(engine,[text for _,text in pending],prompts,saved)
    errors = []
    with store.conn:
        for (node,text), result in zip(pending,results,strict=True):
            if 'error' in result:
                errors.append(dict(dataset=name,node=node,**result))
                defer(store,name,node,text,result,work)
                continue
            save_extraction(store,name,node,text,result)
    count = store.conn.execute("SELECT count(*) FROM records WHERE dataset=? AND part='openie'",(name,)).fetchone()[0]
    stats = dict(stage='shared_openie',dataset=name,documents=count,total=total,first=first,last=last,
                 deferred_nodes=[e['node'] for e in errors],pending=len(pending_ids(store,name)),
                 nodes=[i for i,_ in pending if i not in {e['node'] for e in errors}],
                 recovered={i:r['recovery'] for (i,_),r in zip(pending,results) if 'recovery' in r},
                 new=len(pending)-len(errors),seconds=time.monotonic()-started,at=time.time(),
                 calls=sum(len(r['calls']) for r in results),
                 truncated=sum(c['finish_reason']=='length' for r in results for c in r['calls']))
    write(work/'progress.json',stats)
    with (work/'shared_batches.jsonl').open('a') as log:
        print(json.dumps(stats),file=log)
    if errors:
        print('Deferred OpenIE rows',name,stats['deferred_nodes'],flush=True)


def run(method):
    assert method in (*METHODS,'openie-helper')
    manifest = read(POOL/'manifest.json')
    assert manifest['templates']==template_hash()
    prompts = templates()
    work = BASE/method
    store = Store(POOL)
    with closing(store.conn):
        run_datasets(store, prompts, work)
    write(work/'openie_complete.json',dict(stage='openie',datasets=list(NAMES),shared=str(POOL)))


def run_datasets(store, prompts, work):
    store.conn.execute('PRAGMA busy_timeout=30000')
    prepare_deferred(store)
    engine = None
    review = {}
    for name in NAMES:
        manifest = read(POOL/'manifest.json')
        size = manifest.get('dataset_batches',{}).get(name,manifest['batch_size'])
        assert 0 < size <= manifest['batch_size']
        assert corpus_hash(name)==manifest['corpus_sha256'][name]
        total = splits(name)[2]
        with (POOL/(name+'.lock')).open('a+b') as lock:
            while True:
                done = store.ids(name,'openie') | pending_ids(store,name)
                if len(done)==total:
                    break
                blocked = set()
                with corpus(name).open() as stream:
                    rows = enumerate(stream)
                    for first in range(0,total,size):
                        block = list(itertools.islice(rows,size))
                        assert len(block)==min(size,total-first)
                        if all(i in done for i,_ in block):
                            continue
                        if engine is None:
                            engine = Engine(manifest['batch_size'])
                        try:
                            fcntl.lockf(lock,fcntl.LOCK_EX|fcntl.LOCK_NB,len(block),first)
                        except BlockingIOError:
                            continue
                        try:
                            deferred = process_block(store,engine,name,block,prompts,work,total)
                            if deferred:
                                blocked.update(deferred)
                        finally:
                            fcntl.lockf(lock,fcntl.LOCK_UN,len(block),first)
                    assert not stream.readline()
                completed = store.ids(name,'openie') | pending_ids(store,name)
                if len(completed)!=total:
                    if blocked and len(completed | blocked)==total:
                        unresolved = [i for i in blocked-completed
                                      if (POOL/f'{name}.{i//size*size}.failed.json').exists()]
                        if unresolved:
                            raise RuntimeError(f'Repair required before export: {name}/{min(unresolved)}')
                    time.sleep(3)
        if pending_ids(store,name):
            if engine is None:
                engine=Engine(manifest['batch_size'])
            left=backfill(store,name,engine,prompts,work,size)
            if left:
                review[name]=left
                continue
        assert len(store.ids(name,'openie'))==total
        export_dataset(store,name,total)
    if review:
        raise RuntimeError(f'OpenIE review required after full pass: { {n:len(v) for n,v in review.items()} }')
