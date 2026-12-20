"""Protocol tests use scripted model replies and no dataset labels."""
import unittest
from types import SimpleNamespace
from interaction import Episode, INVALID


class Graph:
    global_config = SimpleNamespace(max_qa_steps=1, qa_top_k=5)

    def __init__(self):
        self.calls = []

    def retrieve(self, queries):
        self.calls.append(('initial', queries))
        return [SimpleNamespace(docs=['initial '+str(i) for i in range(7)])]

    def search(self, query, num_to_retrieve, return_scores):
        self.calls.append((query, num_to_retrieve))
        return ['title\nbody'], [1.]


def turn(ep, raw):
    return ep.advance(dict(raw=raw, output_tokens=1))


class Protocol(unittest.TestCase):
    def test_last_search(self):
        ep = Episode(Graph(), 'q', ['A'], True)
        for i in range(4):
            self.assertIn('Doc 1(Title: title) body', turn(ep, '<search>x</search>'))
        turn(ep, '<answer>A</answer>')
        self.assertEqual(ep.pred, 'A')
        self.assertEqual(ep.graph.calls, [('x', 3)]*4)

    def test_no_extra_search(self):
        ep = Episode(Graph(), 'q', ['A'], True)
        for i in range(4):
            self.assertEqual(turn(ep, 'plain A'), INVALID)
        turn(ep, '<search>x</search>')
        self.assertEqual(ep.failure, 'turn_limit')
        self.assertEqual(ep.graph.calls, [])

    def test_answer_always_terminates(self):
        for train in (True, False):
            for value in ('B', 'outside'):
                ep = Episode(Graph(), 'q', ['A','B'], train)
                turn(ep, f'<answer>{value}</answer>')
                self.assertTrue(ep.done)
                self.assertFalse(ep.direct)
                self.assertEqual(ep.pred, 'B' if value == 'B' else None)

    def test_eval_direct(self):
        ep = Episode(Graph(), 'q', ['A'], False)
        turn(ep, '<search>x</search>')
        prompt = turn(ep, 'no action')
        self.assertIn('initial 4', prompt)
        self.assertNotIn('initial 5', prompt)
        self.assertNotIn('body', prompt)
        turn(ep, 'Answer: A')
        self.assertEqual(ep.pred, 'A')
        self.assertEqual(ep.graph.calls, [('initial', ['q']), ('x', 5)])

    def test_eval_after_invalid(self):
        ep = Episode(Graph(), 'q', ['A'], False)
        self.assertEqual(turn(ep, 'no action'), INVALID)
        turn(ep, '<answer>A</answer>')
        self.assertFalse(ep.direct)
        self.assertEqual(ep.pred, 'A')


if __name__ == '__main__':
    unittest.main()
