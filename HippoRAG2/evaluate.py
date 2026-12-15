"""Index the node corpus and classify nodes with HippoRAG2."""
from common import read, space, write
from hippo_index_recovery import index_hippo
from retrieval import evaluate, parse_answer


def open_graph(work, llm, encoder, documents):
    from hipporag import HippoRAG
    from hipporag.utils.config_utils import BaseConfig

    space()
    cfg = BaseConfig(seed=43, openie_ner_max_tokens=2048,
                     openie_triple_max_tokens=2048, max_new_tokens=2048)
    cfg.llm_base_url = 'local://qwen35-off2048'
    if work.name == 'ogbn-arxiv' and (work / 'knn-resume.json').is_file():
        if (work / 'edge-resume.json').exists():
            from hippo_compact import CompactHippo as HippoRAG
        else:
            from hippo_arxiv import ArxivHippo as HippoRAG
    graph = HippoRAG(
        global_config=cfg, save_dir=str(work), llm_model_name='Qwen3.5-4B',
        embedding_model_name='e5-base-v2', extraction_llm=llm, qa_llm=llm,
        embedding_model=encoder, index_identity='Qwen3.5-4B-off2048+e5-base-v2-v1',
    )
    path = work / 'openie_results_ner_Qwen3.5-4B.json'
    if not path.exists():
        cache = read(work / 'openie_cache.json')
        assert [d['passage'] for d in cache['docs']] == documents
        cache['provenance'] = graph._current_openie_provenance()
        write(path, cache)
        del cache
    if not (work / 'indexed.json').exists():
        index_hippo(graph, work, documents)
        write(work / 'indexed.json', dict(documents=len(documents)))
    graph.prepare_retrieval_objects()
    return graph


def predict(model, graph, question, options, llm):
    result = graph.retrieve([question], num_to_retrieve=5)[0]
    content = 'Use these retrieved passages to answer.\n' + '\n\n'.join(result.docs) + '\n\n' + question
    raw = model.generate([dict(role='user', content=content)])
    pred = parse_answer(raw['raw'], options)
    return dict(
        pred=pred, failure=None if pred is not None else 'missing_or_invalid_answer',
        interactions=1, reader=raw, question=question, docs=result.docs, filter=llm.calls.copy(),
        total_tokens=sum(r['output_tokens'] for r in llm.calls) + raw['output_tokens'],
    )


if __name__ == '__main__':
    evaluate(open_graph, predict)
