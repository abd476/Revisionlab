import unittest
from src.beemo import screen


class BeemoTests(unittest.TestCase):
    row = dict(id=1, prompt_id="p", category="Rewrite", model="example",
               model_output="They may receive approximately 10 reports on Tuesday.",
               human_edits="They may receive about 10 reports on Tuesday.",
               human_output="independent response", gpt_edits="synthetic response")

    def test_expert_field_only(self):
        pairs, excluded = screen([self.row])
        self.assertFalse(excluded)
        self.assertEqual(pairs[0]["revision"], self.row["human_edits"])
        self.assertEqual(pairs[0]["review_status"], "pending")
        self.assertNotIn("training_ok", pairs[0])

    def test_duplicates_and_claim_changes(self):
        edited = self.row["human_edits"]
        pairs, rejected = screen([self.row, self.row,
            dict(self.row, human_edits=edited.replace("10", "20"),
                 model_output=self.row["model_output"].replace("They", "We")),
            dict(self.row, human_edits=edited.replace("may ", ""),
                 model_output=self.row["model_output"].replace("They", "We"))])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(rejected, {"duplicate": 1, "number": 1, "qualification": 1})
