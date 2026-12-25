"""Gather local research candidates from pinned WikiSplit and EASSE checkouts."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import re
from src.expand import words, guard


def collect(wiki,easse,inputs,output,limit=100000):
    seen=set()
    def key(text):
        return ' '.join(words(text))
    for archive in ['rewrite-input.zip','additional-data.zip']:
        with ZipFile(inputs/archive) as z:
            for name in z.namelist():
                if name=='rows.json' or name.endswith('.jsonl'):
                    rows=json.loads(z.read(name)) if name=='rows.json' else map(json.loads,z.read(name).splitlines())
                    for r in rows:
                        seen.update(map(key,[r['draft'],r.get('revision','')]+r.get('references',[])))
    stats={}
    with ZipFile(output,'w',ZIP_DEFLATED) as out:
        for ds,target in [('googlecomp','comp'),('pwkp','simp'),('wikisplit','split')]:
            for split in ['valid','test']:
                prefix=ds+'.'+split+('.untok.' if ds=='wikisplit' else '.')
                a,b=[(easse/ds/(prefix+s)).read_text(encoding='utf8').splitlines() for s in ('orig',target)]
                rows=[]
                for i,(x,y) in enumerate(zip(a,b,strict=True)):
                    k,l=key(x),key(y)
                    if k==l or k in seen or l in seen:
                        continue
                    seen.update([k,l])
                    rows.append(dict(index=i,draft=x,revision=y,role='evaluation_only'))
                stats[prefix]=dict(raw=len(a),kept=len(rows))
                out.writestr(prefix+'jsonl',''.join(json.dumps(r)+'\n' for r in rows))
        rows=[]
        with ZipFile(wiki/'train.tsv.zip') as z:
            for i,line in enumerate(z.open('train.tsv'),1):
                if i>limit:
                    break
                x,_,y=line.decode().strip().partition('\t')
                if y.count('<::::>')!=1 or not 80<=len(x)<=240 or not x[0].isupper():
                    continue
                x,y=[re.sub(r' +([.,?!:;])',r'\1',t.replace(' <::::> ',' ')) for t in (x,y)]
                if not x.endswith('.') or not y.endswith('.') or re.search(r'[^a-zA-Z ,.-]',x+y):
                    continue
                k,l=key(x),key(y)
                if k==l or k in seen or l in seen or len(set(k.split())-set(l.split()))>2 or len(set(l.split())-set(k.split()))>3:
                    continue
                if guard(x,y)!='pass':
                    continue
                seen.update([k,l])
                rows.append(dict(line=i,draft=x,revision=y,role='pending_semantic_review'))
        stats['wiki_train']=dict(scanned=min(i,limit),kept=len(rows))
        out.writestr('wiki-train.jsonl',''.join(json.dumps(r)+'\n' for r in rows))
        out.write(wiki/'README.md','WikiSplit-README.md')
        out.writestr('sources.txt','https://github.com/google-research-datasets/wiki-split/tree/80f5bddf42d1a68201b7b107ee4b8d86d82e9fde (CC BY-SA 4.0, Wikipedia contributors, split markers and punctuation normalized)\nhttps://github.com/feralvam/easse/tree/6a4352ec299ed03fda8ee45445ca43d9c7673e89/easse/resources/data/test_sets (evaluation only, check each upstream license before reuse)')
        out.writestr('counts.json',json.dumps(stats,indent=2))
    print(stats)


if __name__=='__main__':
    import sys
    collect(*map(Path,sys.argv[1:5]),limit=int(sys.argv[5]) if len(sys.argv)>5 else 100000)
