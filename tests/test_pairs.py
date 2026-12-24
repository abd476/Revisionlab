import csv
from pathlib import Path
import tempfile
import unittest
from src.pairs import load


class PairTests(unittest.TestCase):
    def fixture(self, **change):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "pairs.csv"
        keys = Path("docs/collection.csv").read_text().strip().split(",")
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            for split in ("train", "dev", "test"):
                row = {key: key + split for key in keys}
                row.update(split=split, training_ok="yes", withdrawn="no", review_status="accept")
                if split == "test":
                    row.update(change)
                writer.writerow(row)
        return path

    def test_valid(self):
        self.assertEqual(len(load(self.fixture())["train"]), 1)

    def test_block(self):
        for change in [dict(withdrawn="yes"), dict(training_ok=""), dict(editor_id="editor_idtrain"),
                       dict(review_status="reject"), dict(revision=" DRAFTtrain "), dict(brief_id="brief_iddev")]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                load(self.fixture(**change))
