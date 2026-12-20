"""Graph-CoT step protocol. No test labels are passed to the model or tools."""
import re


def commands(line):
    if line.startswith('Finish'):
        return [line]
    return re.findall(r'\w+\[.*?\]', line)


def execute(line, graph, retriever):
    if not line.strip():
        return ['Empty action. Try the action again.'], None
    feedback = []
    for command in commands(line):
        match = re.fullmatch(r'(\w+)\[(.+)\]', command)
        if not match:
            feedback.append('Malformed action. Use Tool[arguments].')
            continue
        action, arg = match.groups()
        if action == 'Finish':
            return feedback, arg.strip().strip('"\'')
        if action == 'RetrieveNode':
            node = retriever.search(arg.strip().strip('"\''), 1)
            feedback.append(f'The ID of this retrieval target node is {node}.'
                            if node is not None else 'No matching node. Try another query.')
            continue
        if action not in ('NodeFeature', 'NeighbourCheck', 'NodeDegree'):
            feedback.append('Invalid action. Use RetrieveNode, NodeFeature, NeighbourCheck, NodeDegree or Finish.')
            continue
        parts = [p.strip().strip('"\'') for p in arg.split(',')]
        attr = 'text' if action == 'NodeFeature' else 'connected'
        if len(parts) != 2 or parts[1] != attr or parts[0] not in graph:
            feedback.append(f'Check the node ID and arguments. Use {action}[node_id, {attr}].')
            continue
        node = parts[0]
        if action == 'NodeFeature':
            feedback.append(f"The text feature of {node} is: {graph[node]['features']['text']}")
        else:
            links = graph[node]['neighbors']['connected']
            feedback.append(f'The connected neighbors of {node} are: {links}.'
                            if action == 'NeighbourCheck' else f'The connected degree of {node} is: {len(links)}.')
    return feedback, None


def solve(questions, graph, retriever, template, length, generate, max_steps):
    states = [dict(scratch='', answer=None, steps=0, stop='step_limit', trace=[]) for _ in questions]
    active = list(range(len(states)))
    for step in range(1, max_steps + 1):
        batch = []
        for i in active:
            s = states[i]
            if length(template(questions[i], s['scratch'])) > 10000:
                s['stop'] = 'context_limit'
            else:
                batch.append(i)
        if not batch:
            break
        for role in ('Thought', 'Action'):
            prompts = []
            for i in batch:
                s = states[i]
                s['scratch'] += f'\n{role} {step}:'
                prompts.append(template(questions[i], s['scratch']))
            outputs = generate(prompts)
            if len(outputs) != len(batch):
                raise RuntimeError('Incomplete generation batch')
            for i, (line, reason) in zip(batch, outputs):
                s = states[i]
                if role == 'Thought':
                    s['trace'].append({})
                s['trace'][-1][role] = dict(text=line, reason=reason)
                s['scratch'] += ' ' + line
        active = []
        for i in batch:
            s = states[i]
            s['steps'] = step
            obs, answer = execute(s['trace'][-1]['Action']['text'], graph, retriever)
            s['scratch'] += f'\nObservation {step}: ' + ' '.join(obs)
            if answer is None:
                active.append(i)
            else:
                s.update(answer=answer, stop='finish')
    return states
