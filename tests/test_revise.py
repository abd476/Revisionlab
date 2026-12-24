import unittest
from src.revise import check


class RevisionChecks(unittest.TestCase):
    def test_retain_draft(self):
        s = "This may reduce costs by 10% [1]."
        for before,after in [("may","will"),("10%","11%"),("[1]","[2]"),("may","may not")]:
            self.assertEqual(s,check(s,s.replace(before,after))[0])

    def test_suggestion(self):
        self.assertEqual("review",check("We purchased 8 books.","We bought 8 books.")[1])

    def test_unit_change(self):
        self.assertEqual("number",check("A distance of 10 km.","A distance of 10 cm.")[1])
