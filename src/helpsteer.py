"""Download and screen HelpSteer3 Edit, retaining source partitions for review."""
import gzip
import hashlib
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from urllib.request import urlopen
from src.collect import key
from src.revise import check

REV = 'f6d145777bcbde96137596340fab89793acd1031'
BASE = f'https://huggingface.co/datasets/nvidia/HelpSteer3/resolve/{REV}/edit/'
HASHES = {
    'validation':'80ac8fa3d204e71778aa7a09e1f8050d247b758d85f8a6d27014757aaef8c74c',
    'train':'c0d4208ddedd1bb66845fd29ff8be2549e8dde7dda720af944bd9308df688df2',
}
ROOT = Path('data/helpsteer')


def classify(row, seen, contexts):
    if row['language']!='english' or row['domain']!='general':
        return 'domain_or_language',None
    a,b=(row[k].strip() for k in ('original_response','edited_response'))
    x,y=key(a),key(b)
    context=hashlib.sha256(json.dumps(row['context'],sort_keys=True).encode()).hexdigest()
    duplicate=x in seen or y in seen or context in contexts
    seen.update([x,y])
    contexts.add(context)
    if duplicate or x==y:
        return 'duplicate_or_unchanged',None
    if min(len(x.split()),len(y.split()))<10 or max(len(x.split()),len(y.split()))>220:
        return 'length',None
    if re.search(r'@|https?://|www\.|(?:\d[ .()-]*){9}|```',a+' '+b,re.I):
        return 'contacts_or_code',None
    status=check(a,b)[1]
    if status!='review':
        return status,None
    if SequenceMatcher(None,x.split(),y.split(),autojunk=False).ratio()<.75:
        return 'low_overlap',None
    return 'pending',dict(draft=a,revision=b,review_status='pending',context_hash=context)


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    seen,contexts=set(),set()
    for name in ('beemo/candidates','coauthor/interior','iterater/train','iterater/dev','iterater/test'):
        for line in Path('data',name+'.jsonl').read_text(encoding='utf8').splitlines():
            r=json.loads(line)
            seen.update(key(r[k]) for k in ('draft','revision'))
    report=dict(source=BASE,hashes=HASHES,splits={})
    for split,sha in HASHES.items():
        path=ROOT/(split+'.jsonl.gz')
        if not path.exists():
            with urlopen(BASE+path.name,timeout=180) as response:
                blob=response.read()
            if hashlib.sha256(blob).hexdigest()!=sha:
                raise ValueError('Unexpected source bytes')
            path.write_bytes(blob)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError('Corrupt cache')
        counts=Counter()
        with gzip.open(path) as rows,(ROOT/(split+'.jsonl')).open('w',encoding='utf8') as output:
            for i,line in enumerate(rows):
                status,pair=classify(json.loads(line),seen,contexts)
                counts[status]+=1
                if pair:
                    output.write(json.dumps(dict(source='NVIDIA HelpSteer3 Edit',split=split,line=i+1,**pair))+'\n')
        report['splits'][split]=dict(raw=sum(counts.values()),counts=dict(counts))
    Path('reports/helpsteer.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)

if __name__=='__main__':
    main()
