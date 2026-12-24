"""Train a reference preference baseline on screened human edits, dev evaluation only."""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.collect import ROOT


def pairs(split):
    return [json.loads(x) for x in (ROOT/(split+".jsonl")).read_text(encoding="utf8").splitlines()]


def main():
    train,dev=pairs("train"),pairs("dev")
    vec=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=3)
    vec.fit([r[k] for r in train for k in ("draft","revision")])

    def delta(rows):
        return vec.transform([r["revision"] for r in rows])-vec.transform([r["draft"] for r in rows])

    from scipy.sparse import vstack
    diff=delta(train)
    clf=LogisticRegression(fit_intercept=False,solver="liblinear",random_state=42)
    clf.fit(vstack([diff,-diff]),np.repeat([1,0],len(train)))
    margins=clf.decision_function(delta(dev))
    comparisons=[len(r["draft"])-len(r["revision"]) for r in dev]

    def summarize(values):
        a=np.array(values)
        return {"preferred":int((a>0).sum()),"tied":int((a==0).sum()),
                "rejected":int((a<0).sum()),"tie_adjusted":float(((a>0)+0.5*(a==0)).mean())}

    report=dict(train=len(train),dev=len(dev),learned=summarize(margins),shorter=summarize(comparisons))
    Path("models").mkdir(exist_ok=True)
    Path("models/preference.json").write_text(json.dumps(dict(terms=vec.get_feature_names_out().tolist(),
        idf=vec.idf_.tolist(),coef=clf.coef_[0].tolist())))
    Path("reports/preference.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
