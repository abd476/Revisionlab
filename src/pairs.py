"""Validate approved private editing pairs without echoing participant text."""
import csv
from pathlib import Path

DEFAULT = Path("data/private/pairs.csv")


def load(path=DEFAULT):
    groups = {"train": [], "dev": [], "test": []}
    seen, ids = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for n, row in enumerate(csv.DictReader(stream), 2):
            def field(key):
                return (row.get(key) or "").strip()

            def require(condition, reason):
                if not condition:
                    raise ValueError(f"Row {n}: {reason}")

            split = field("split")
            require(split in groups, "invalid split")
            require(field("training_ok") == "yes" and field("withdrawn") == "no"
                    and field("review_status") == "accept", "approval missing")
            for key in ("pair_id", "source_group", "prompt_id", "brief_id", "editor_id",
                        "consent_ref", "reviewer_id", "draft", "revision", "generator_version"):
                require(field(key), f"missing {key}")
            require(field("reviewer_id") != field("editor_id"), "independent review required")
            require(field("pair_id") not in ids, "duplicate ID")
            ids.add(field("pair_id"))
            for key in ("editor_id", "source_group", "prompt_id", "brief_id", "draft", "revision"):
                value = " ".join(field(key).casefold().split())
                tag = ("text" if key in ("draft", "revision") else key, value)
                require(seen.setdefault(tag, split) == split, f"split overlap in {key}")
            groups[split].append((field("draft"), field("revision")))
    if not all(groups.values()):
        raise ValueError("Provide train, dev and test rows")
    return groups


if __name__ == "__main__":
    print({k: len(v) for k, v in load().items()})
