from pathlib import Path
from hashlib import sha256
from difflib import SequenceMatcher
import json
from src.editor import fit,suggest

raw=Path('data/raw')
Path('models').mkdir(exist_ok=True)
Path('reports').mkdir(exist_ok=True)
def split(s):
    return int(sha256(s.casefold().encode()).hexdigest(),16)%10

def train():
    import numpy as np

    seen=set()
    train,test=[],[]
    with (raw/'complex').open(encoding='utf8') as a,(raw/'simple').open(encoding='utf8') as b:
        for s,t in zip(a,b,strict=True):
            s,t=s.strip(),t.strip()
            if not s or not t or s.casefold() in seen:
                continue
            seen.add(s.casefold())
            (test if split(s)==0 else train).append((s,t))
    learned=fit(train)
    review=json.loads(Path('reviewed.json').read_text())
    rules={k:v for k,v in learned.items() if review.get(k)==v[0]}
    Path('models/editor.json').write_text(json.dumps(rules,indent=2,sort_keys=True))
    changes=[]
    for s,t in test:
        y=suggest(s,rules)
        if y!=s:
            def score(x):
                return SequenceMatcher(None,x.split(),t.split(),autojunk=False).ratio()
            changes.append(np.sign(score(y)-score(s)))
    return dict(train_pool=len(train),test=len(test),rules=len(rules),changed=len(changes),
                closer=changes.count(1),farther=changes.count(-1),tied=changes.count(0))

def audit():
    import numpy as np
    import pyarrow.parquet as pq
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import GroupKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import roc_auc_score

    pairs=[json.loads(line) for line in (raw/'train.jsonl').read_text(encoding='utf-8').splitlines()]
    docs=pq.read_table(raw/'document.parquet').to_pylist()
    def model():
        return make_pipeline(TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2),
                             LogisticRegression(max_iter=500))
    X=np.array([p[k] for p in pairs for k in ('ai_text','human_text')])
    y=np.tile([1,0],len(pairs))
    groups=np.repeat([p['category'] for p in pairs],2)
    scores=np.zeros(len(y))
    for tr,te in GroupKFold(5).split(X,y,groups):
        scores[te]=model().fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
    m=model().fit(X,y)
    v,c=m.steps[0][1],m.steps[1][1]
    Path('models/style.json').write_text(json.dumps(dict(terms=v.get_feature_names_out().tolist(),
        idf=v.idf_.tolist(),coef=c.coef_[0].tolist(),bias=float(c.intercept_[0]))))
    assert all(len(r['data'])==1 for r in docs)
    z=[r['data'][0] for r in docs]
    truth=np.array([s['author']=='Bot' for s in z])
    pred=m.predict_proba([s['text'] for s in z])[:,1]
    return dict(pairs=len(pairs),category_grouped_auc=roc_auc_score(y,scores),
                external_auc=roc_auc_score(truth,pred),bot=int(truth.sum()),user=int((~truth).sum()),
                flagged_user=int(sum((pred>=.5)&~truth)),flagged_bot=int(sum((pred>=.5)&truth)))
if __name__=='__main__':
    metrics={'style':audit(),'editor':train()}
    print(metrics)
    Path('reports/metrics.json').write_text(json.dumps(metrics,indent=2))
