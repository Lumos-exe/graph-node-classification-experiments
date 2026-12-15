"""Node classification and scoring for HippoRAG2."""
import json
import re

from common import (
    BASE, NAMES, Store, classes, corpus, finish_scores, score_dataset,
    space, splits, write,
)


def parse_answer(raw, options):
    answers = re.findall(r'<answer>\s*(.*?)\s*</answer>', raw, re.I | re.S)
    if not answers:
        return None
    return next((c for c in options if c.casefold() == answers[-1].strip().casefold()), None)


def target(text, options):
    return ('Classify the following target.\n' + text + '\nCandidate categories: '
            + json.dumps(options) + '\nReturn one exact category inside <answer>...</answer>.')


def evaluate(open_graph, predict):
    work = BASE / 'hipporag2'
    if not (work / 'openie/complete.json').is_file():
        raise SystemExit('Run python3 HippoRAG2/extract.py first.')
    for name in NAMES:
        if not (work / name / 'openie_cache.json').is_file():
            raise FileNotFoundError(f'Missing OpenIE cache for {name}')

    import adapters
    from model import Model

    model = Model()
    llm = adapters.LocalLLM(model)
    encoder = adapters.E5()
    store = Store(work)
    cache = {}

    def dataset(name):
        # Hold only one dataset's graph and corpus in memory.
        if name not in cache:
            cache.clear()
            docs = []
            with corpus(name).open() as stream:
                for line in stream:
                    row = json.loads(line)
                    docs.append(f"Node {row['id']}\n{row['contents']}")
            graph = open_graph(work / name, llm, encoder, docs)
            cache[name] = (graph, docs, classes(name))
        return cache[name]

    from hippo_index_recovery import completed_score
    scores = {}
    for name in NAMES:
        train_ids, test, _ = splits(name)
        previous = completed_score(store, work, name, train_ids, test)
        if previous is not None:
            scores[name] = previous
            print('HIPPO_REUSE', name, previous['total'], flush=True)
            continue
        print('HIPPO_LOAD', name, flush=True)
        graph, docs, options = dataset(name)
        for part, ids in [('train_smoke', train_ids[:1]), ('test', test)]:
            done = store.ids(name, part)
            for j, node in enumerate(ids):
                if node in done:
                    continue
                if j % 16 == 0:
                    space()
                question = target(docs[node], options)
                llm.calls.clear()
                row = predict(model, graph, question, options, llm)
                store.put(name, node, part, row)
                if j % 5 == 0:
                    write(work / 'progress.json', dict(stage='evaluation', dataset=name,
                                                       part=part, count=j + 1))
        scores[name] = score_dataset(store, work, name, test)
        del graph, docs
    finish_scores(work, scores)
