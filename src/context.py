"""Estimate whether a reviewed substitution improves reference similarity."""
import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import re
import sys

from src.train import split

RAW = Path("data/raw")
WEIGHTS = Path("models/context.json")
PROTECTED = re.compile(r'https?://\S+|\S+@\S+|`[^`]*`|"[^"]*"|“[^”]*”|\[[^\]]*\]')


def candidates(text, rules):
    protected = [m.span() for m in PROTECTED.finditer(text)]
    for key, (new, _) in rules.items():
        for m in re.finditer(r"(?<![\w-])"+re.escape(key)+r"(?![\w-])", text):
            if any(a < m.end() and b > m.start() for a,b in protected):
                continue
            left = text[:m.start()].lower().split()
            right = text[m.end():].lower().split()
            before, after = (left or ["^"])[-1], (right or ["$"])[0]
            feats = {f"rule={key}":1, f"prev={before}":1, f"next={after}":1,
                     f"after={key}|{after}":1, "number_after":int(after[0].isdigit())}
            yield text[:m.start()]+new+text[m.end():], feats


def edit(text, rules, model):
    best, answer = 0., text
    for proposal, features in candidates(text, rules):
        value = model["intercept"] + sum(model["coef"].get(k,0)*v for k,v in features.items())
        if value > best:
            best, answer = value, proposal
    return answer


def gain(source, proposed, target):
    def score(s):
        return SequenceMatcher(None, s.split(), target.split(), autojunk=False).ratio()
    return score(proposed)-score(source)


def corpus(prefix=""):
    with (RAW/(prefix+"complex")).open(encoding="utf8") as a, (RAW/(prefix+"simple")).open(encoding="utf8") as b:
        for x,y in zip(a,b,strict=True):
            yield x.strip(), y.strip()


def train(rules):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import Ridge

    seen, dev, features, labels = set(), [], [], []
    pattern = re.compile("|".join(map(re.escape,rules)))
    for source,target in corpus():
        if not source or not target or source.casefold() in seen:
            continue
        seen.add(source.casefold())
        if split(source)==0:
            dev.append((source,target))
        elif pattern.search(source):
            for proposal, f in candidates(source,rules):
                features.append(f)
                labels.append(gain(source,proposal,target))
    vec=DictVectorizer()
    clf=Ridge(alpha=20,solver="lsqr").fit(vec.fit_transform(features),labels)
    model=dict(intercept=float(clf.intercept_),coef=dict(zip(vec.get_feature_names_out(),clf.coef_)))
    WEIGHTS.write_text(json.dumps(model))
    metrics={"training_proposals":len(labels)}
    external=[(s,t) for s,t in corpus("test.") if s.casefold() not in seen]
    for name, examples in [("development",dev),("external",external)]:
        counts=Counter()
        for s,t in examples:
            if not pattern.search(s):
                continue
            y=edit(s,rules,model)
            if y!=s:
                delta=gain(s,y,t)
                counts["closer" if delta>0 else "farther" if delta<0 else "tied"]+=1
        metrics[name]=dict(total=len(examples),changed=counts.total(),**counts)
    print(metrics)
    Path("reports/context.json").write_text(json.dumps(metrics,indent=2))


if __name__=="__main__":
    rules=json.loads(Path("models/editor.json").read_text())
    if len(sys.argv)==1:
        train(rules)
    else:
        print(edit(" ".join(sys.argv[1:]), rules, json.loads(WEIGHTS.read_text())))
