import unittest
from src.expand import guard
from src.rewrite import decide,weights


class RewriteTests(unittest.TestCase):
    def test_weight_insertions(self):
        self.assertEqual(weights([4,3,7],[4,1,7,2]),[1.,3.,1.,3.])

    def test_reject_cosmetic_copy(self):
        self.assertEqual(guard('We met in June.', 'We met in June!'),'copy_or_punctuation')

    def test_disallow_numbers_and_names(self):
        a='We sent Alice 20 reports.'
        for b in ('We sent Bob 20 reports.', 'We sent Alice 21 reports.'):
            self.assertNotEqual(guard(a,b),'pass')

    def test_modality(self):
        self.assertNotEqual(guard('We should leave today.', 'We will leave today.'),'pass')

    def test_two_directions(self):
        r=dict(role='candidate',guard='pass',draft='One example.',revision='An example.')
        self.assertEqual(decide(r,.92,.45),'meaning_unconfirmed')
        self.assertEqual(decide(r,.23,.99),'meaning_unconfirmed')
        self.assertEqual(decide(r,-1,.99),'overlength')
        self.assertEqual(decide(r,.92,.95),'research_train')

    def test_held_groups_stay_out(self):
        for reason in ['terms_hold','group_hold','validation_hold','context_hold']:
            self.assertEqual(decide(dict(role=reason,guard='pass'),1,1),reason)
