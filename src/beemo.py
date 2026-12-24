"""Collect public Beemo candidates for review. No private approvals inferred."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen
from src.collect import key
from src.revise import check

REV = "9c014107fe9b85c4c784c1ce3a43b0b7b0a6d162"
URL = f"https://huggingface.co/datasets/toloka/beemo/resolve/{REV}/data/train-00000-of-00001.parquet"
SHA = "5df88f7941e873db3c6e2be4e4085db50fa824f7fc626685f0e317e935a188db"
ROOT = Path("data/beemo")


def screen(rows):
    counts, seen, accepted = Counter(), set(), []
    for row in rows:
        a, b = (str(row[k] or "").strip() for k in ("model_output", "human_edits"))
        x, y = key(a), key(b)
        if not x or not y or x == y:
            reason = "empty_or_unchanged"
        elif x in seen or y in seen:
            reason = "duplicate"
        elif re.search(r"@|https?://|(?:\d[ .()-]*){9}", a+" "+b, re.I):
            reason = "contact_or_url"
        elif min(len(x.split()),len(y.split())) < 6 or max(len(x.split()),len(y.split())) > 300:
            reason = "word_count"
        else:
            _, reason = check(a,b)
        if reason == "review":
            seen.update((x,y))
            accepted.append(dict(pair_id="beemo-"+str(row["id"]), prompt_id=row["prompt_id"],
                generator=row["model"], category=row["category"], draft=a, revision=b,
                review_status="pending", source_revision=REV))
        else:
            counts[reason] += 1
    return accepted, counts


def save(rows):
    pairs, counts = screen(rows)
    report = dict(source=URL, sha256=SHA, records=len(rows), pending_review=len(pairs),
                  excluded=dict(counts), categories=dict(Counter(p["category"] for p in pairs)),
                  training_approved=0)
    with (ROOT/"candidates.jsonl").open("w", encoding="utf8", newline="\n") as stream:
        for pair in pairs:
            stream.write(json.dumps(pair, ensure_ascii=False)+"\n")
    (ROOT/"summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    import pyarrow.parquet as pq
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT/"raw.parquet"
    if not path.exists():
        with urlopen(URL, timeout=180) as response:
            blob = response.read()
        if sha256(blob).hexdigest() != SHA:
            raise ValueError("Unexpected dataset hash")
        path.write_bytes(blob)
    if sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected cached dataset hash")
    save(pq.read_table(path, columns=["id","prompt_id","category","model",
                                      "model_output","human_edits"]).to_pylist())
