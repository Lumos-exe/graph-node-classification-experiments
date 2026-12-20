"""Node classification and scoring for RouteRAG."""
import gc
import json

from common import (
    WORK, INDEX, REUSE, verify_index, check_run, NAMES, Store, classes, corpus, finish_scores, score_dataset,
    space, splits, write,
)


def check_extraction(work):
    if not (work / 'openie/complete.json').is_file():
        raise SystemExit('Run python3 RouteRAG/extract.py first.')
    for name in NAMES:
        if not (work / name / 'openie_cache.json').is_file():
            raise FileNotFoundError(f'Missing OpenIE cache for {name}')

def target(text, options):
    return ('Classify the following target.\n' + text + '\nCandidate categories: '
            + json.dumps(options) + '\nReturn one exact category inside <answer>...</answer>.')


def evaluate(open_graph, predict):
    check_run()
    work = WORK
    if REUSE:
        for name in NAMES:
            verify_index(name, splits(name)[2])
    else:
        check_extraction(work)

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
            gc.collect()
            docs = []
            with corpus(name).open() as stream:
                for line in stream:
                    row = json.loads(line)
                    docs.append(f"Node {row['id']}\n{row['contents']}")
            graph = open_graph(INDEX / name, llm, encoder, docs)
            cache[name] = (graph, docs, classes(name))
        return cache[name]

    from route_policy import train
    train(model, work, dataset)
    scores = {}
    for name in NAMES:
        train_ids, test, _ = splits(name)
        graph, docs, options = dataset(name)
        # Training rewards depend on measured retrieval time. Only optimize
        # reset-vector assembly after the last optimizer update.
        graph.fast_eval = True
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
