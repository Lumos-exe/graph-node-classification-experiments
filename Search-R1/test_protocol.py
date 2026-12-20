import unittest
from types import SimpleNamespace
from protocol import rollouts, statistics


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert not kwargs['enable_thinking']
        return 'prompt'

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=list(text.encode()))

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()


class SearchProtocol(unittest.TestCase):
    def search(self, query, k):
        self.assertEqual(k, 3)
        self.calls.append(query)
        return ['document'*100]

    def simulate(self, replies):
        self.calls = []
        def post(url, payload):
            batch = replies.pop(0)
            self.assertEqual(len(payload['prompt']), len(batch))
            return dict(choices=[dict(index=i, token_ids=[42], text=t, finish_reason='stop')
                                 for i,t in enumerate(batch)])
        rows = [dict(prompt=[], data_source='graph') for _ in replies[0]]
        return rollouts(post, '', Tokenizer(), rows, {'graph':self}, 1, 2, 2048, 2048, 16384, 1.)[1]

    def test_two_searches_then_answer(self):
        a, b = self.simulate([['<answer>A</answer>', '<search>x</search>'],
                              ['<search>y</search>'], ['<answer>B</answer>']])
        self.assertEqual(self.calls, ['x','y'])
        self.assertEqual([a['prediction'], b['prediction']], ['A','B'])
        self.assertEqual(len(b['turns'][2]['prefix_ids']), 6+2*501)
        self.assertEqual(statistics([a,b])['generated_loss_tokens'], 4)

    def test_last_search_not_executed(self):
        s, = self.simulate([['bad'], ['<search>query</search>'], ['<search>again</search>']])
        self.assertEqual(self.calls, ['query'])
        self.assertIn('invalid', Tokenizer().decode(s['turns'][1]['prefix_ids']))
        self.assertIsNone(s['prediction'])
