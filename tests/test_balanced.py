import unittest
from src.balanced import screen, examples
from src.suggestions import filter_edit


class BalancedTests(unittest.TestCase):
    def test_screen(self):
        row=dict(draft='The shop opened and it sold fruit.',revision='The shop opened. It sold fruit.')
        self.assertEqual(screen(row,[.99,.99]),'eligible')
        self.assertEqual(screen(row,[.99,.8]),'meaning_uncertain')
        self.assertEqual(screen(row,[.99,-1]),'overlength')
        self.assertEqual(screen(dict(row,revision='The shop opened. It sold coffee.'),[.99,.99]),'content')

    def test_template_forms(self):
        rows=list(examples())
        self.assertEqual(len(rows),900)
        self.assertTrue(all('submiting' not in r['draft'] for r in rows))

    def test_consistent_local_edits(self):
        a='The staff conducted a review of the records.'
        b='The staff reviewed the records.'
        self.assertEqual(filter_edit(a,b,[.99,.99]),b)
        for bad in ('The staff review the records.', 'The staff reviewed their records.'):
            self.assertEqual(filter_edit(a,bad,[.99,.99]),a)
        for score in ([.7,.99],[.99,float('nan')],[]):
            self.assertEqual(filter_edit(a,b,score),a)

    def test_protected(self):
        for suffix in [' on May 3.', ' [source].', ' before closing.', '. It was late.']:
            a='We conducted a review of the records'+suffix
            b='We reviewed the records'+suffix
            self.assertEqual(filter_edit(a,b,[1,1]),a)
