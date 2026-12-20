"""Train the retrieval policy and evaluate RouteRAG on node classification."""
import shutil

from common import REUSE, space, write
from retrieval import evaluate


def open_graph(work, llm, encoder, documents):
    import adapters
    import routerag
    from routerag.utils.config_utils import BaseConfig

    space()
    path = work / 'openie_results_ner_Qwen3.5-4B.json'
    if REUSE and (not path.is_file() or not (work / 'indexed.json').is_file()):
        raise FileNotFoundError(f'Incomplete index at {work}')
    if not path.exists():
        temp = path.with_suffix('.partial')
        shutil.copyfile(work / 'openie_cache.json', temp)
        temp.replace(path)
    adapters.current_llm, adapters.current_encoder = llm, encoder
    cfg = BaseConfig(enable_vllm=False)
    factory = routerag.RouteRAG
    if work.name == 'ogbn-arxiv' and (work / 'compact-enabled.json').exists():
        from route_memory import Route
        factory = Route
    graph = factory(global_config=cfg, reader_name='Qwen3.5-4B', save_dir=str(work),
                    llm_model_name='Qwen3.5-4B', embedding_model_name='e5-base-v2')
    if not (work / 'indexed.json').exists():
        if REUSE:
            raise RuntimeError('Refusing to rebuild an existing index')
        graph.index(documents)
        write(work / 'indexed.json', dict(documents=len(documents)))
    graph.prepare_retrieval_objects()
    return graph


def predict(model, graph, question, options, llm):
    from route_policy import rollout
    return rollout(model, graph, question, options, sampling=False)


if __name__ == '__main__':
    evaluate(open_graph, predict)
