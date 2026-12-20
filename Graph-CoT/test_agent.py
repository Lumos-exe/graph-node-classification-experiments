import unittest
from agent import solve, execute


class GraphProtocol(unittest.TestCase):
    graph = {'1': {'features': {'text': 'example'}, 'neighbors': {'connected': [2, 3]}}}

    def test_multiple(self):
        obs, result = execute('NodeFeature[1, text], NodeDegree[1, connected]', self.graph, None)
        self.assertEqual(len(obs), 2)
        self.assertIn('example', obs[0])
        self.assertIn('2', obs[1])
        self.assertIsNone(result)

    def test_feedback(self):
        for cmd in ('NodeFeature[1, price]', 'NodeDegree[1, wrong]', 'NeighbourCheck[2, connected]'):
            obs, answer = execute(cmd, self.graph, None)
            self.assertIn('Check', obs[0])
            self.assertIsNone(answer)

    def test_two_calls(self):
        prompts = []
        batches = iter([['read', 'ready'], ['NodeFeature[1, text]', 'Finish[B]'],
                        ['ready'], ['Finish[A]']])
        def generate(batch):
            prompts.extend(batch)
            return [(x, 'stop') for x in next(batches)]
        states = solve(['a', 'b'], self.graph, None, str.__add__, len, generate, 10)
        self.assertEqual([r['steps'] for r in states], [2, 1])
        self.assertEqual([r['answer'] for r in states], ['A', 'B'])
        self.assertTrue(prompts[2].endswith('Thought 1: read\nAction 1:'))
        self.assertIn('example', prompts[4])

    def test_limits(self):
        states = solve(['a'*10000, 'b'*10001, 'c'], {}, None, str.__add__, len,
                       lambda batch: [('bad', 'stop') for _ in batch], 10)
        self.assertEqual([s['steps'] for s in states], [1, 0, 10])
        self.assertEqual([s['stop'] for s in states], ['context_limit', 'context_limit', 'step_limit'])
