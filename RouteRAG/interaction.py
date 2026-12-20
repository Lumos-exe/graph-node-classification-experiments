"""RouteRAG interaction rules. No model, label or optimizer access."""
import re
import time

INVALID = ('\nMy previous action is invalid. If I want to search, I should put the query '
           'between <search> and </search>. If I want to give the final answer, I should '
           'put the answer between <answer> and </answer>. Let me try again.\n')
ACTION = re.compile(r'<(search|answer)>(.*?)</\1>', re.S)


def category(value, options):
    return next((c for c in options if value.strip().casefold() == c.casefold()), None)


def observation(docs, training):
    text = ''
    for i, doc in enumerate(docs, 1):
        title, sep, body = doc.partition('\n')
        if not sep and not training:
            title, body = 'Document', doc
        text += f'Doc {i}(Title: {title}) {body}\n'
    if training:
        text = ' ' + text.strip() + ' '
    return f'\n\n<information>{text}</information>\n\n'


class Episode:
    def __init__(self, graph, question, options, training):
        self.graph, self.question, self.options = graph, question, options
        self.training = training
        self.turns = []
        self.done = self.direct = False
        self.pred = self.failure = None
        self.seconds = 0.
        self.limit = 4 if training else graph.global_config.max_qa_steps
        self.topk = 3 if training else graph.global_config.qa_top_k
        if not training:
            start = time.monotonic()
            self.initial = graph.retrieve(queries=[question])[0].docs[:self.topk]
            self.seconds = time.monotonic() - start

    def finish(self, value):
        self.done = True
        self.pred = category(value, self.options)
        self.failure = None if self.pred is not None else 'invalid_category'

    def advance(self, row):
        if self.done:
            raise RuntimeError('episode already finished')
        self.turns.append(row)
        raw = row['raw']
        if self.direct:
            row['direct'] = True
            answer = re.search(r'<answer>(.*?)</answer>', raw, re.S)
            self.finish(answer[1] if answer else raw.split('Answer:', 1)[-1])
            return
        if self.training:
            match = ACTION.search(raw)
        else:
            tag = 'search' if '<search>' in raw.lower() else 'answer'
            match = re.search(fr'<({tag})>(.*?)</\1>', raw, re.I | re.S)
        if match and match[1].lower() == 'answer':
            self.finish(match[2])
            return
        if len(self.turns) > self.limit:
            if self.training:
                self.done, self.failure = True, 'turn_limit'
                return
            self.direct = True
            return ''.join(f'Wikipedia Title: {d}\n\n' for d in self.initial) + 'Question: ' + self.question
        if not match:
            row['invalid_action'] = True
            return INVALID
        query = match[2].strip()
        start = time.monotonic()
        docs = self.graph.search(query, num_to_retrieve=self.topk, return_scores=True)[0]
        elapsed = time.monotonic() - start
        self.seconds += elapsed
        row.update(query=query, documents=docs, search_seconds=elapsed)
        return observation(docs, self.training)

    def result(self):
        return dict(pred=self.pred, question=self.question, turns=self.turns,
                    retrieval_seconds=self.seconds, failure=self.failure,
                    interactions=sum('documents' in t for t in self.turns),
                    total_tokens=sum(t['output_tokens'] for t in self.turns))
