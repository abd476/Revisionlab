"""Build a research-only IteraTeR candidate pool. No private approvals inferred."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.request import urlopen

from src.revise import check

ROOT = Path("data/iterater")
REV = "e22e0371dac444239b944f9293f5b491d62b73f0"
BASE = "https://huggingface.co/datasets/wanyu/IteraTeR_human_sent/resolve/" + REV
HASHES = {
    "test": "1a30452c33bd5379ff56159016d68ecd7e2669ede1e4ea77244c6e300952e9cb",
    "dev": "7e60c860608a853e55e3b702d104039ab15235e732e5bbe78bade0b81a739189",
    "train": "0b1d1dbe74e2a68495cd0770746899c354cf6787450fc6b14b7ee1f95914eb4c",
}


def fetch(split):
    path = ROOT / (split + ".json")
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(f"{BASE}/{path.name}",timeout=90) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != HASHES[split]:
        raise ValueError("Unexpected bytes for " + split)
    if not path.exists():
        path.write_bytes(data)
    return [json.loads(line) for line in data.splitlines()]


def key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def screen(rows, reserved_ids, reserved_text):
    reasons, kept, seen = Counter(), [], set()
    for r in rows:
        source, target = r["before_sent"].strip(), r["after_sent"].strip()
        a,b = key(source),key(target)
        if r["doc_id"] in reserved_ids:
            reason = "overlapping_document"
        elif a in reserved_text or b in reserved_text:
            reason = "overlapping_text"
        elif r["labels"] not in {"clarity","fluency","style"}:
            reason = "intent"
        elif a==b or a in seen:
            reason = "duplicate_or_unchanged"
        elif min(len(s.split()) for s in (source,target))<6 or max(len(s.split()) for s in (source,target))>100:
            reason = "length"
        elif re.search(r"@|https?://|(?:\d[ .()-]*){9}",source+" "+target):
            reason = "contact_or_url"
        else:
            _,reason=check(source,target)
            if reason=="review":
                kept.append(dict(doc_id=r["doc_id"],draft=source,revision=target,intent=r["labels"]))
                seen.add(a)
                continue
        reasons[reason]+=1
    return kept, dict(reasons)


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    reserved_ids,reserved_text=set(),set()
    report={"revision":REV,"splits":{}}
    for split in ("test","dev","train"):
        rows=fetch(split)
        kept,reasons=screen(rows,reserved_ids,reserved_text)
        ids={r["doc_id"] for r in rows}
        report["splits"][split]=dict(raw=len(rows),kept=len(kept),
            overlap_ids=len(ids & reserved_ids),excluded=reasons,
            intent=dict(Counter(r["intent"] for r in kept)))
        reserved_ids.update(ids)
        reserved_text.update(key(r[k]) for r in rows for k in ("before_sent","after_sent"))
        with (ROOT / (split+".jsonl")).open("w",encoding="utf8") as out:
            for pair in kept:
                out.write(json.dumps(pair)+"\n")
    Path("reports").mkdir(exist_ok=True)
    Path("reports/collection.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
