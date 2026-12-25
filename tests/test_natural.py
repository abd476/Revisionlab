import unittest

from src.natural import concise, review, safe, words


class NaturalTests(unittest.TestCase):
    def test_keep_sensitive_claims(self):
        for a,b in [
            ('We received 42 applications in June.', 'In June we received 42 applications.'),
            ('The result may be inaccurate.', 'The result may be wrong.'),
            ('The study did not prove causation.', 'The study did not cause causation.'),
            ('We are currently reviewing your application.', 'We are reviewing your application for review.'),
            ('I left my keys on the table.', 'On the table I left my keys.'),
        ]:
            self.assertFalse(safe(a,b))

    def test_direct_verb(self):
        self.assertTrue(safe('The team made a decision to postpone the launch.',
                             'The team decided to postpone the launch.'))

    def test_training_filters(self):
        r=dict(source='gec',draft='She went to office before lunch.',revision='She went to the office before lunch.')
        self.assertEqual(review(r,(.99,.99),set()),'pass')
        self.assertEqual(review(r,(.99,.91),set()),'meaning_uncertain')
        self.assertEqual(review(r,(.99,.99),{tuple(words(r['draft']))}),'overlap')
        self.assertEqual(review(dict(r,source='neutralize'),(.99,.99),set()),'stance_risk')

    def test_templates(self):
        rows=list(concise())
        self.assertEqual(len({r['draft'] for r in rows}),180)
        self.assertTrue(all(r['draft']!=r['revision'] for r in rows))

    def test_choose_requires_a_proposal(self):
        from src.natural import choose
        a='The board made a decision to close the office.'
        b='The board decided to close the office.'
        self.assertEqual(choose(a,a),a)
        self.assertEqual(choose(a,b),b)
        self.assertEqual(choose(a,b.replace('the office','their office')),a)

    def test_reject_unsupported_edits(self):
        from src.natural import choose
        for a,b in [('I put the bread in the oven.','I put bread in the oven.'),
                    ('The manager made an announcement about a merger.','The manager announced about a merger.'),
                    ('We made a decision to sell 20 cars.','We decided to sell 20 cars.')]:
            self.assertEqual(choose(a,b),a)
