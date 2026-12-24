"""Build a local research bundle from public datasets and the previous adapter."""
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
from urllib.request import urlopen
from zipfile import ZipFile, ZIP_DEFLATED
from difflib import SequenceMatcher
from collections import Counter
from src.collect import key
from src.revise import check
from src.pilot import FILES

ROOT=Path('data')
SOURCES={
 'coedit':('https://huggingface.co/datasets/grammarly/coedit/resolve/e9a255c33ef910bc33a9d2b522653fa87521583e/',
           '9827b75183d6d06d1e0a48cfb4d5c849a8ae2eec4e05a6f887c40824cf2c1dc9',
           '2913249158d6a178dc638e870212ff8a432d128eb6b4bdbe969ee805e6063ce3'),
 'quality':('https://huggingface.co/datasets/nvidia/HelpSteer3/resolve/f6d145777bcbde96137596340fab89793acd1031/edit_quality/',
            '6c89444f8be151b62a0e0d9693d470fbd21ccd226c656fa788556ab650df8184',
            '5df23b690d2d3fb8347d9fcf0e15f521d580a1d3347f68d4815b378a28ba0d1f')}
MODAL=r"\b(?:can|should|would|will|every|always|sometimes|often|more|less|almost|few|none|without|rarely|unless|except|each|before|after|some|most|any)\b"


def words(text):
    return re.findall(r"\w+",key(text))


def guard(a,b):
    if words(a)==words(b):
        return 'copy_or_punctuation'
    if re.search(r'@|https?://|www\.|(?:\d[ .()-]*){9}|```',a+' '+b,re.I):
        return 'contact_or_code'
    status=check(a,b)[1]
    if status!='review':
        return status
    if Counter(re.findall(MODAL,key(a)))!=Counter(re.findall(MODAL,key(b))):
        return 'scope'
    def names(s):
        return set(re.findall(r'(?<![.?!] )\b[A-Z][a-z]{2,}\b',s[1:])) | set(re.findall(r'\b[A-Z]{2,}\b',s))
    if (names(a)-set(b.split()))-names(b) or (names(b)-set(a.split()))-names(a):
        return 'name'
    if b.count('"')%2 or b.count('(')!=b.count(')'):
        return 'punctuation'
    return 'pass'


def read(name):
    return [json.loads(x) for x in (ROOT/(name+'.jsonl')).read_text(encoding='utf8').splitlines()]


def fetch(source,split):
    url,v,t=SOURCES[source]
    p=ROOT/source/(split+'.jsonl'+('.gz' if source=='quality' else ''))
    p.parent.mkdir(exist_ok=True)
    blob=p.read_bytes() if p.exists() else urlopen(url+p.name,timeout=180).read()
    if hashlib.sha256(blob).hexdigest()!=(v if split=='validation' else t):
        raise ValueError('Unexpected upstream bytes')
    if not p.exists():
        p.write_bytes(blob)
    return map(json.loads,(gzip.decompress(blob) if source=='quality' else blob).splitlines())


def build(adapter,output):
    groups=json.loads((ROOT/'groups.json').read_text())
    co={r['session']+':'+str(r['event_index']):r['session'] for r in read('coauthor/interior')}
    be={'%s'%r['pair_id']:r for r in read('beemo/candidates')}
    audit=read('audit')
    blocked=set()
    for r in audit:
        if r['decision']=='dev' and r['id'] in co:
            blocked.update(groups[co[r['id']]])
    rows=[]
    def add(id,source,a,b,role):
        rows.append(dict(id=id,source=source,draft=a,revision=b,role=role,guard=guard(a,b)))
    for r in audit:
        if r['decision']=='dev':
            add(str(r['index']),'pilot',r['draft'],r['revision'],'dev')
        if r['decision']!='hold':
            continue
        role='candidate'
        if r['id'] in co:
            g=groups.get(co[r['id']])
            if not g or blocked.intersection(g):
                role='group_hold'
            elif not r['draft'][0].isupper() or r['revision'][-1] not in '.?!':
                role='context_hold'
        elif not be[r['id']]['generator'].startswith(('mistralai/','HuggingFaceH4/zephyr-')):
            role='terms_hold'
        add(str(r['index']),r['source'],r['draft'],r['revision'],role)
    for split in ('validation','train'):
        for r in read('helpsteer/'+split):
            add('hs-'+split+'-'+str(r['line']),'HelpSteer3',r['draft'],r['revision'],
                'validation_hold' if split=='validation' else 'candidate')
    assert len(rows)==858
    seen=set()
    for r in audit+rows+sum([read('iterater/'+s) for s in ('dev','train','test')],[]):
        seen.update(key(r[k]) for k in ('draft','revision'))
    for s in ('jfleg-dev','jfleg-test','asset-valid','asset-test'):
        for r in read(s):
            seen.update(map(key,[r['draft']]+r['references']))
    stats={}
    rng=random.Random(42)
    for split in ('validation','train'):
        for source in ('quality','coedit'):
            candidates=[]
            counts=Counter()
            for i,r in enumerate(fetch(source,split),1):
                counts['raw']+=1
                if source=='quality':
                    if r['language']!='english' or r['domain']!='general':
                        continue
                    a,b=r['original_response'],r['good_edited_response']
                    task='feedback'
                else:
                    task=r['task']
                    if task not in ('paraphrase','simplification','clarity') or ': ' not in r['src']:
                        continue
                    a,b=r['src'].split(': ',1)[1],r['tgt']
                a,b=a.strip(),b.strip()
                x,y=key(a),key(b)
                if x in seen or y in seen:
                    continue
                seen.update([x,y])
                if min(len(words(a)),len(words(b)))<6 or max(len(words(a)),len(words(b)))>(160 if source=='quality' else 50):
                    continue
                if guard(a,b)!='pass' or SequenceMatcher(None,words(a),words(b),autojunk=False).ratio()>.89:
                    continue
                candidates.append(dict(id=f'{source}-{split}-{i}',source=task,draft=a,revision=b,
                                       role='eval' if split=='validation' else 'extra',guard='pass'))
                counts[task]+=1
            rng.shuffle(candidates)
            (ROOT/source/(split+'-screened.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in candidates))
            stats[source+'-'+split]=dict(counts)
            if source=='coedit':
                for task,limit in [('paraphrase',4000),('simplification',1200),('clarity',350)]:
                    rows.extend([x for x in candidates if x['source']==task][:limit if split=='train' else 120])
    Path('reports/expansion.json').write_text(json.dumps(stats,indent=2)+'\n')
    with ZipFile(adapter) as old,ZipFile(output,'w',ZIP_DEFLATED) as z:
        for name in FILES:
            z.writestr(name,old.read(name))
        z.writestr('rows.json',json.dumps(rows))
    print(stats,Counter(r['role'] for r in rows),hashlib.sha256(json.dumps(rows).encode()).hexdigest())


if __name__=='__main__':
    import sys
    build(*sys.argv[1:])
