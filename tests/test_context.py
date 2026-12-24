import unittest
from src.context import edit


class ContextTests(unittest.TestCase):
    rules = {"approximately": ["about", 102]}

    def test_protected(self):
        for text in ['"approximately 15"', 'https://foo.org/approximately', '[approximately]', 'pre-approximately']:
            self.assertEqual(text, edit(text,self.rules,dict(intercept=1,coef={})))

    def test_abstain(self):
        text = "We got approximately 30 votes."
        self.assertEqual(text, edit(text,self.rules,dict(intercept=-1,coef={})))
        self.assertEqual("We got about 30 votes.", edit(text,self.rules,dict(intercept=1,coef={})))
