from pathlib import Path
"""Batch the two OpenIE stages, keeping each document's prompts and audit trace."""
import hashlib
import json
import os
import re

from common import BASE, S, PYTHON, read
from openie import parse


class Engine:
    def __init__(self, batch_size=32):
        cache = BASE / 'openie-runtime'
        cache.mkdir(exist_ok=True)
        for key in ('XDG_CACHE_HOME', 'VLLM_CACHE_ROOT', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'CUDA_CACHE_PATH'):
            os.environ[key] = str(cache / key)
        os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
        os.environ['PATH'] = str(PYTHON.parent) + os.pathsep + os.environ['PATH']
        os.environ['VLLM_USE_FLASHINFER_SAMPLER'] = '0'
        os.environ['VLLM_NO_USAGE_STATS'] = '1'
        from vllm import LLM
        from transformers import AutoTokenizer
        path = str(S / 'models/Qwen3.5-4B')
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.llm = LLM(model=path, dtype='bfloat16', seed=43,
                       max_model_len=16384, max_num_seqs=batch_size,
                       max_num_batched_tokens=4096, gpu_memory_utilization=.82,
                       enforce_eager=True, generation_config='vllm',
                       limit_mm_per_prompt={'image': 0, 'video': 0}, disable_log_stats=True)

    def generate(self, messages, retry=False):
        from vllm import SamplingParams
        prompts = []
        sizes = []
        params = []
        for turns in messages:
            text = self.tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
            ids = self.tok.encode(text, add_special_tokens=False)
            sizes.append(len(ids))
            if len(ids) > 14336:
                ids = ids[:7168] + ids[-7168:]
            prompts.append({'prompt_token_ids': ids})
            seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) if retry else None
            params.append(SamplingParams(temperature=.3 if retry else 0., top_p=.9 if retry else 1.,
                                         max_tokens=2048, top_k=50 if retry else -1, seed=seed))
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        replies = []
        for size, prompt, result in zip(sizes, prompts, outputs, strict=True):
            assert list(result.prompt_token_ids) == prompt['prompt_token_ids']
            out = result.outputs[0]
            if out.finish_reason not in ('stop', 'length'):
                raise RuntimeError(f'Unexpected generation end: {out.finish_reason}')
            replies.append(dict(raw=self.tok.decode(out.token_ids, skip_special_tokens=True),
                                input_tokens=size, input_truncated=size > 14336,
                                output_tokens=len(out.token_ids),
                                finish_reason='eos' if out.finish_reason == 'stop' else 'length'))
        return replies


def templates():
    assets = read(Path(__file__).resolve().parent / 'assets.json')
    assert assets['routerag'] == assets['hipporag2']
    return assets['hipporag2']


def recover_source_format(row, calls, key, passage):
    """Handle two complete replies using only verbatim values from the passage."""
    if not passage or not all(c.get('finish_reason')=='eos' for c in calls):
        return False
    header, _, body = passage.partition('\n')
    if not re.fullmatch(r'Node [0-9]+',header) or not body:
        return False
    # The upstream offline extractors return an empty list on a missing
    # field. Limit this fallback to two exact echoes of the source placeholder.
    if body in ('Text too short to summarize. Please provide more content.',
                'Text is too short to summarize. Please provide more content for a proper summary.'):
        try:
            echoed = all(json.loads(c['raw'])=={'error':body} for c in calls)
        except ValueError:
            echoed = False
        if echoed and key in ('named_entities','triples'):
            field = 'extracted_entities' if key=='named_entities' else 'extracted_triples'
            row[field]=[]
            row['recovery']='source_placeholder_echo'
            return True
    # Both offline implementations use [] on a missing JSON field. Never
    # turn prose answers to source questions into evidence about the graph.
    if (key in ('named_entities','triples') and body.startswith('Question: ')
            and body.rstrip().endswith('?') and all(
                c['raw'].strip() and not any(mark in c['raw'] for mark in ('{','}','[',']','```'))
                and not c.get('input_truncated') for c in calls)):
        field='extracted_entities' if key=='named_entities' else 'extracted_triples'
        row[field]=[]
        row['recovery']='question_prose_after_retry'
        return True
    # Only escape inch marks in a complete dimension copied from the source.
    for c in calls:
        raw = c['raw']
        repaired = raw
        for match in re.finditer(r'(?<![\d.])\d+(?:\.\d+)?"(?:[xX×]\d+(?:\.\d+)?")+',
                                 body):
            dimension = match.group()
            repaired = repaired.replace(dimension,json.dumps(dimension,ensure_ascii=False)[1:-1])
        if repaired!=raw:
            try:
                values = parse(repaired,key,recover_inches=True)
            except ValueError:
                continue
            row['extracted_entities' if key=='named_entities' else 'extracted_triples']=values
            row['recovery']='verbatim_monitor_dimensions'
            return True
    if key!='named_entities':
        return False
    # The first response can contain source spans while the retry only
    # identifies the node. Require both headers, strict schemas and exact spans.
    candidates=[]
    for c in calls:
        raw=c['raw'].strip()
        if raw.startswith('```json') and raw.endswith('```'):
            raw=raw[7:-3].strip()
        try:
            data=json.loads(raw)
        except ValueError:
            return False
        if not isinstance(data,dict) or set(data)!={key} or not isinstance(data[key],list):
            return False
        if not all(isinstance(x,dict) and set(x) in ({'text','type'},{'text','label'})
                   and all(isinstance(v,str) and v.strip() for v in x.values()) for x in data[key]):
            return False
        candidates.append([x['text'] for x in data[key]])
    first, retry=candidates
    if (len(first)>1 and first[0]==header and retry==[header]
            and all(span in body for span in first[1:])):
        row.update(extracted_entities=first,recovery='typed_verbatim_spans_node_only_retry')
        return True
    return False


def recover_triple_bracket(row, calls):
    """Repair a single array terminator outside strings, retaining both raw replies."""
    if not all(c.get('finish_reason')=='eos' for c in calls) or calls[0]['raw']!=calls[1]['raw']:
        return False
    raw=calls[0]['raw'].strip()
    if raw.startswith('```json') and raw.endswith('```'):
        raw=raw[7:-3].strip()
    try:
        json.loads(raw)
        return False
    except json.JSONDecodeError as exc:
        pos=exc.pos
        if exc.msg!="Expecting ',' delimiter" or raw[pos:pos+1]!='}':
            return False
    try:
        pairs=json.loads(raw[:pos]+']'+raw[pos+1:],object_pairs_hook=list)
    except ValueError:
        return False
    if not isinstance(pairs,list) or len(pairs)!=1 or not isinstance(pairs[0],tuple):
        return False
    name,values=pairs[0]
    if name!='triples' or not isinstance(values,list) or not values or not all(
        isinstance(t,list) and len(t)==3 and all(isinstance(v,str) for v in t) for t in values):
        return False
    row.update(extracted_triples=values,recovery='matching_triple_bracket')
    return True


def recover_failed_stage(row, key, passage=None):
    calls = [c for c in row['calls'] if c['field']==key]
    if len(calls)!=2:
        return False
    if key=='triples' and recover_triple_bracket(row,calls):
        return True
    if recover_source_format(row,calls,key,passage):
        return True
    if key=='triples' and all(c['finish_reason']=='length' and c.get('output_tokens')==2048 for c in calls):
        # Both upstream offline extractors use [] on invalid JSON. Do not
        # turn an incomplete generation or its repeated fragments into facts.
        row.update(extracted_triples=[],recovery='empty_triples_after_two_truncations')
        return True
    if key=='named_entities':
        candidates = []
        for c in calls:
            raw = c['raw'].strip()
            if raw.startswith('```json') and raw.endswith('```'):
                raw = raw[7:-3].strip()
            try:
                data = json.loads(raw)
            except ValueError:
                break
            if not isinstance(data,list) or not data or not all(
                isinstance(x,dict) and set(x)<={'entity','type','description'}
                and isinstance(x.get('entity'),str) and x['entity'].strip() for x in data):
                break
            candidates.append([x['entity'] for x in data])
        if len(candidates)==2 and candidates[0]==candidates[1]:
            row.update(extracted_entities=candidates[0],recovery='matching_entity_arrays')
            return True
        # Only accept a single verbatim "X or Y" split across otherwise
        # identical lists. Keep the original greedy answer, never merge lists.
        if len(candidates)==2 and passage and all(c.get('finish_reason')=='eos' for c in calls):
            first, retry = candidates
            header, _, body = passage.partition('\n')
            if first[0]==retry[0]==header and header.startswith('Node ') and len(retry)==len(first)+1:
                for j,entity in enumerate(first[1:],1):
                    pair=entity.split(' or ')
                    if (len(pair)==2 and all(s.strip() for s in pair) and entity in body
                            and first[:j]+pair+first[j+1:]==retry):
                        row.update(extracted_entities=first,recovery='verbatim_or_entity_array')
                        return True
        candidates = []
        for c in calls:
            try:
                raw = c['raw']
                data = json.JSONDecoder().raw_decode(raw[raw.index('{'):])[0][key]
            except (ValueError, KeyError, TypeError):
                return False
            if not isinstance(data,list) or not data or not all(
                isinstance(x,dict) and set(x)=={'text','type'} and isinstance(x['text'],str)
                and isinstance(x['type'],str) for x in data):
                return False
            candidates.append([x['text'] for x in data])
        if candidates[0]==candidates[1]:
            row.update(extracted_entities=candidates[0],recovery='matching_typed_entities')
            return True
    return False


def extract_batch(engine, texts, prompts, saved=None, *, recover=recover_failed_stage):
    results = [dict(calls=[]) for _ in texts]
    for i,prior in (saved or {}).items():
        row = {k:prior[k] for k in ('calls','extracted_entities') if k in prior}
        if not recover(row,row['calls'][-1]['field'],texts[i]):
            raise ValueError('Unrecognized saved failure')
        results[i] = row

    def stage(key, field, requests):
        pending = list(requests)
        for attempt in range(2):
            if not pending:
                return
            replies = engine.generate([requests[i] for i in pending], retry=bool(attempt))
            failed = []
            for i, reply in zip(pending, replies, strict=True):
                results[i]['calls'].append(dict(field=key, **reply))
                try:
                    results[i][field] = parse(reply['raw'], key)
                except ValueError:
                    failed.append(i)
            pending = failed
        for i in pending:
            for reply in results[i]['calls'][-2:]:
                try:
                    results[i][field] = parse(reply['raw'], key, recover_inches=True)
                    break
                except ValueError:
                    continue
            else:
                if not recover(results[i],key,texts[i]):
                    results[i]['error'] = f'Failed OpenIE parse twice: {key}'

    ner = {}
    for i, text in enumerate(texts):
        if 'extracted_entities' in results[i]:
            continue
        messages = [dict(m) for m in prompts['ner']]
        messages[-1]['content'] = text
        ner[i] = messages
    stage('named_entities', 'extracted_entities', ner)
    triples = {}
    for i, result in enumerate(results):
        if 'error' in result or 'extracted_triples' in result:
            continue
        tail = prompts['frame'].format(passage=texts[i], named_entity_json=json.dumps(
            {'named_entities': result['extracted_entities']}))
        triples[i] = prompts['triples'] + [dict(role='user', content=tail)]
    stage('triples', 'extracted_triples', triples)
    return results
