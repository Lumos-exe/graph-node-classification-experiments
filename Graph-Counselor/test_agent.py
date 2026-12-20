import unittest
from agent import solve


class Tools:
    def __init__(self):
        self.actions = []

    def execute(self, command):
        self.actions.append(command)
        self.read_ids = []
        if command == 'Feature[42, text]':
            self.read_ids.append('42')
            return 'sample text', None
        if command.startswith('Finish['):
            return 'Finished.', command[7:-1]
        return 'Invalid action syntax.', None


class Scripted:
    def __init__(self, actions, judgments=()):
        self.actions = iter(actions)
        self.judgments = iter(judgments)
        self.prompts = []

    def generate(self, msgs, temp, one):
        prompt = msgs[1]['content']
        role = prompt.rsplit('Your role is ', 1)[1].split('.')[0]
        if role == 'Action':
            self.prompts.append(prompt)
            return dict(raw=next(self.actions))
        if role == 'judge':
            return dict(raw=next(self.judgments))
        return dict(raw='Consider evidence.')


class Protocol(unittest.TestCase):
    def test_repeated_reads_are_executed_and_reset(self):
        read = 'Feature[42, text]'
        commands = [read, read, 'Finish[A]', read, 'Finish[B]']
        m, t = Scripted(commands, ['[no]', '[yes]']), Tools()
        row = solve(m, t, 'pubmed', 42, ['A','B'])
        self.assertEqual(t.actions, commands)
        self.assertEqual(row['repeated_reads'], 1)
        self.assertIn('Already read this attempt: 42', m.prompts[1])
        self.assertIn('last read repeated', m.prompts[2])
        self.assertIn('not been read', m.prompts[3])
        self.assertEqual((row['first'], row['pred']), ('A', 'B'))

    def test_invalid_commands_consume_steps(self):
        t = Tools()
        row = solve(Scripted(['bad'] * 30), t, 'pubmed', 42, ['A','B'])
        self.assertEqual(len(t.actions), 30)
        self.assertIsNone(row['pred'])

    def test_no_category_repair(self):
        m = Scripted(['Finish[other]'] * 3)
        row = solve(m, Tools(), 'pubmed', 42, ['A','B'])
        self.assertEqual(row['failure'], 'invalid_category')
        self.assertIsNone(row['pred'])


if __name__ == '__main__':
    unittest.main()
