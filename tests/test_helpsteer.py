import unittest
from src.helpsteer import classify


class HelpSteerTests(unittest.TestCase):
    row = dict(language='english',domain='general',context=['sample'],
        original_response='The two boats may reach the larger harbor late this evening.',
        edited_response='The two boats may reach the larger harbor later this evening.')

    def test_overlap(self):
        seen,contexts=set(),set()
        self.assertEqual(classify(self.row,seen,contexts)[0],'pending')
        self.assertEqual(classify(self.row,seen,contexts)[0],'duplicate_or_unchanged')

    def test_claim_change(self):
        row=dict(self.row,edited_response=self.row['edited_response'].replace('may','will'))
        self.assertEqual(classify(row,set(),set())[0],'qualification')
