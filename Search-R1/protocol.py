"""Shared Search-R1 action protocol for training and evaluation."""
import re

PROTOCOL = "two-search-final-off"

ACTION = re.compile(r'<(search|answer)>(.*?)</\1>', re.DOTALL)
INVALID_OBS = ('\nMy previous action is invalid. If I want to search, I should put the query '
               'between <search> and </search>. If I want to give the final answer, I should '
               'put the answer between <answer> and </answer>. Let me try again.\n')


def parse_action(text):
    m = ACTION.search(text)
    return (m.group(1), m.group(2).strip()) if m else (None, '')


def rollouts(post, url, tok, rows, retrievers, n, max_turns, max_new,
             max_prompt, max_context, temperature):
    prompts, prompt_ids = [], []
    for row in rows:
        p = tok.apply_chat_template(list(row['prompt']), tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
        ids = tok(p, add_special_tokens=False).input_ids
        if len(ids) > max_prompt:
            h = max_prompt // 2
            ids = ids[:h] + ids[-(max_prompt-h):]
        prompt_ids.append(ids)
        prompts.append(tok.decode(ids, skip_special_tokens=False))
    states = [dict(ctx_ids=list(prompt_ids[i]), turns=[], done=False, prediction=None,
                   searches=[], invalid_actions=0) for i in range(len(rows)) for _ in range(n)]
    for turn in range(max_turns + 1):
        active = [k for k,s in enumerate(states) if not s['done']]
        if not active:
            break
        for k in active:
            if len(states[k]['ctx_ids']) + max_new > max_context:
                raise RuntimeError(f'Context budget exceeded at trajectory {k}, turn {turn}')
        result = post(url + '/v1/completions', dict(
            model='cur', prompt=[states[k]['ctx_ids'] for k in active], n=1,
            temperature=temperature, max_tokens=max_new,
            stop=['</search>', '</answer>'], include_stop_str_in_output=True,
            return_token_ids=True))
        choices = sorted(result['choices'], key=lambda c:c['index'])
        assert len(choices) == len(active)
        for k,c in zip(active, choices):
            s = states[k]
            ids = c['token_ids']
            if not ids:
                raise ValueError('No generated tokens')
            text = c['text']; action, content = parse_action(text)
            s['turns'].append(dict(text=text, ids=ids,
                prefix_ids=list(s['ctx_ids']), action=action,
                finish_reason=c.get('finish_reason'), loss_tokens=len(ids)))
            s['ctx_ids'].extend(ids)
            if action == 'answer':
                s['prediction'] = content; s['done'] = True
                continue
            if action is None:
                s['invalid_actions'] += 1
            if turn == max_turns:
                s['done'] = True
                continue
            if action == 'search':
                docs = retrievers[rows[k//n]['data_source']].search(content, 3)
                s['searches'].append(dict(query=content, documents=docs, turn=turn))
                obs = '\n\n<information>' + '\n'.join('- '+d for d in docs) + '</information>\n\n'
            else:
                obs = INVALID_OBS
            # Observations enter only the next prefix, never a generated target span.
            obs_ids = tok(obs, add_special_tokens=False).input_ids
            s['turns'][-1].update(observation_tokens=min(len(obs_ids), 500),
                                  observation_truncated=len(obs_ids) > 500)
            s['ctx_ids'].extend(obs_ids[:500])
    return prompts, states


def statistics(states):
    turns = [t for s in states for t in s['turns']]
    return dict(search_calls=sum(len(s['searches']) for s in states),
        invalid_actions=sum(s['invalid_actions'] for s in states),
        answered=sum(s['prediction'] is not None for s in states),
        generated_turns=len(turns),
        truncated_turns=sum(t['finish_reason']=='length' for t in turns),
        generated_loss_tokens=sum(t['loss_tokens'] for t in turns),
        observation_loss_tokens=0)
