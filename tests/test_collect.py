import unittest
from src.collect import screen


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        self.row=dict(doc_id="a",labels="clarity",before_sent="We purchased 12 items from the store.",
                      after_sent="We bought 12 items from the store.")

    def test_split(self):
        for ids,text in [({"a"},set()),(set(),{self.row["after_sent"].lower()})]:
            self.assertFalse(screen([self.row],ids,text)[0])

    def test_reject(self):
        for changes in [dict(labels="meaning-changed"),dict(after_sent="We bought 13 items from the store.")]:
            self.assertFalse(screen([self.row | changes],set(),set())[0])

    def test_deduplicate(self):
        self.assertEqual(len(screen([self.row,self.row],set(),set())[0]),1)
