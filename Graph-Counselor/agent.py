"""Node classification prompts for Graph Counselor's plan, thought and action loop."""
import json
import re
from pathlib import Path

PROMPTS = json.loads(Path(__file__).with_name('prompts.json').read_text())


def solve(model, tools, name, node, options):
    question = f'Target node {node}. Candidates: {json.dumps(options, ensure_ascii=False)}.'
    trace = []
    reflection = ''
    first = None

    def call(role):
        instruction = PROMPTS[role]
        if role in ('Plan', 'Thought', 'Action'):
            if str(node) not in seen:
                hint = 'The target has not been read. Read its text first.'
            else:
                hint = ('Already read this attempt: ' + ', '.join(seen)
                        + '. Use the observations above. Submit the supported category or seek new evidence '
                          'from an unread neighbor or a distinctive keyword.')
                if repeated:
                    hint += ' The last read repeated existing evidence. Choose a different action.'
            instruction = hint + ' ' + instruction
        task = (question + '\nPrevious advice: ' + reflection + '\nThis attempt:\n'
                + '\n'.join(history) + f'\nYour role is {role}. ' + instruction)
        response = model.generate([dict(role='system', content=PROMPTS['system']),
                                   dict(role='user', content=task)],
                                  .3 if role == 'judge' else .7,
                                  role in ('Plan', 'Thought', 'Action'))
        trace.append(dict(role=role, trial=trial, step=step, **response))
        return response['raw'].strip()

    for trial in range(1, 4):
        seen, history = {}, []
        repeated = False
        pred, failure = None, 'step_limit'
        for step in range(1, 11):
            for role in ('Plan', 'Thought', 'Action'):
                reply = call(role)
                line = reply.splitlines()[0] if reply else ''
                line = re.sub(rf'^{role}(?:\s+\d+)?\s*:\s*', '', line, flags=re.I)
                history.append(f'{role} {step}: {line}')
            obs, answer = tools.execute(line)
            duplicates = 0
            for key in tools.read_ids:
                duplicates += int(key in seen)
                seen[key] = None
            repeated = bool(tools.read_ids) and duplicates == len(tools.read_ids)
            trace.append(dict(trial=trial, step=step, action=line, observation=obs,
                              reads=list(tools.read_ids), repeats=duplicates))
            history.append(f'Observation {step}: {obs}')
            if answer is not None:
                pred = next((c for c in options if c.casefold() == answer.casefold()), None)
                failure = None if pred is not None else 'invalid_category'
                break
        if trial == 1:
            first = pred
        if pred is not None:
            verdicts = re.findall(r'\[(yes|no)\]', call('judge'), re.I)
            if verdicts and verdicts[-1].lower() == 'yes':
                break
        if trial < 3:
            reflection = call('reflection')
    return dict(pred=pred, first=first, trace=trace, failure=failure,
                interactions=sum('observation' in x for x in trace),
                total_tokens=sum(x.get('output_tokens', 0) for x in trace),
                repeated_reads=sum(x.get('repeats', 0) for x in trace))
