"""Extract conservative within-suggestion edits from Stanford CoAuthor v1.0."""
import json,zipfile,re,hashlib
from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher
from src.collect import key
from src.revise import check
root=Path('data')
def replay(lines):
    owners=[]
    text=[]
    drafts={}
    touched=set()
    selected=False
    for i,line in enumerate(lines):
        ev=json.loads(line)
        if i==0:
            text=list(ev['currentDoc'])
            owners=[None]*len(text)
        if ev['eventName']=='suggestion-select':
            selected=True
        if not ev['textDelta']:continue
        pos=0
        for op in ev['textDelta']['ops']:
            pos+=op.get('retain',0)
            if pos>len(text): raise ValueError('position')
            if 'insert' in op:
                s=op['insert']
                if not isinstance(s,str) or any(ord(c)>65535 for c in s):raise ValueError('unicode')
                owner=None
                if ev['eventSource']=='api' and selected:
                    owner=i
                    drafts[i]=s
                elif ev['eventSource']=='user' and 0<pos<len(text) and owners[pos-1]==owners[pos]:
                    owner=owners[pos]
                    touched.add(owner)
                text[pos:pos]=list(s)
                owners[pos:pos]=[owner]*len(s)
                pos+=len(s)
            if 'delete' in op:
                end=pos+op['delete']
                if end>len(text):raise ValueError('delete')
                if ev['eventSource']=='user':touched.update(owners[pos:end])
                del text[pos:end]
                del owners[pos:end]
        selected=False
    spans={}
    for j,k in enumerate(owners):
        if k is not None:spans.setdefault(k,[]).append(j)
    return [(i,a,''.join(text[p[0]:p[-1]+1])) for i,a in drafts.items()
            if i in touched and (p:=spans.get(i)) and p[-1]-p[0]+1==len(p)]
def main():
    source=root/'coauthor.zip'
    sha=hashlib.sha256(source.read_bytes()).hexdigest()
    assert sha=='8d7380ca3811c671e774e43bfb9f5d3265e2a5d425788a066a612831aa1e418b'
    stats=Counter()
    seen=set()
    for path in [root/'beemo/candidates.jsonl',*(root/'iterater').glob('*.jsonl')]:
        for line in path.read_text(encoding='utf8').splitlines():
            r=json.loads(line)
            seen.update(key(r[k]) for k in ('draft','revision'))
    dest=root/'coauthor'
    dest.mkdir(exist_ok=True)
    with zipfile.ZipFile(source) as z,(dest/'candidates.jsonl').open('w',encoding='utf8') as out:
        for name in sorted(z.namelist()):
            if not name.endswith('.jsonl'):continue
            stats['session_files']+=1
            try: pairs=replay(z.read(name).splitlines())
            except (KeyError,ValueError,TypeError,IndexError):
                stats['skipped_files']+=1
                continue
            stats['touched_spans']+=len(pairs)
            for i,a,b in pairs:
                a,b=a.strip(),b.strip()
                x,y=key(a),key(b)
                if x==y or x in seen or y in seen:continue
                if min(len(x.split()),len(y.split()))<6 or re.search(r'@|https?://|(?:\d[ .()-]*){9}',a+' '+b):continue
                if check(a,b)[1]!='review' or SequenceMatcher(None,x,y).ratio()<.65:continue
                if x.split()==y.split() or x[-1].isalnum() and y[-1].isalnum() and x.split()[-1]!=y.split()[-1]:continue
                seen.update((x,y))
                out.write(json.dumps(dict(session=Path(name).stem,event_index=i,draft=a,revision=b,source='Stanford CoAuthor v1.0',review_status='pending'))+'\n')
                stats['candidates']+=1
    print(stats)
    (dest/'summary.json').write_text(json.dumps(dict(stats,sha256=sha),indent=2))
if __name__=='__main__':main()
