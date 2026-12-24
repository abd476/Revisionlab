import unittest
from src.review import reason, CHOICES, DEV
from src.pilot import validate

class ReviewTests(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(CHOICES),20)
        self.assertTrue(DEV < CHOICES.keys())
    def test_guard(self):
        row=dict(draft='The shop may receive 42 boxes.',revision='The shop will receive 42 boxes.')
        self.assertEqual(reason(8,row)[0],'exclude')
    def test_wrong_snapshot(self):
        with self.assertRaises(ValueError):
            validate([dict(decision='train')])
