import unittest
from src.editor import suggest,fit
from src.train import split

class EditorTests(unittest.TestCase):
    rules={'utilize':['use',14],'in order to':['to',20]}
    def test_boundary(self):
        self.assertEqual(suggest('They utilize, then reutilize.',self.rules),'They use, then reutilize.')
    def test_one(self):
        self.assertEqual(suggest('We utilize 12 tools in order to write [2].',self.rules),
                         'We utilize 12 tools to write [2].')
    def test_abstain(self):
        self.assertEqual(suggest('Nothing here.',self.rules),'Nothing here.')
    def test_group(self):
        self.assertEqual(split('A draft'),split('a draft'))
    def test_low_support(self):
        self.assertFalse(fit([('We utilize many tools for this work','We use many tools for this work')]))
