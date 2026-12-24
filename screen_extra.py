from pathlib import Path
import hashlib,json,re,collections
def words(s): return re.findall(r"\w+",s.casefold())
pool=[]
for line in Path('data/coauthor/candidates.jsonl').read_text(encoding='utf8').splitlines():
    row=json.loads(line)
    a,b=map(words,(row['draft'],row['revision']))
    if a!=b and a[:1]==b[:1] and a[-1:]==b[-1:] and min(len(a),len(b))>=6:
        pool.append(row)
Path('data/coauthor/interior.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in pool))
stats=json.loads(Path('data/coauthor/summary.json').read_text())
stats.update(interior_word_edits=len(pool),sessions_with_edits=len(set(r['session'] for r in pool)),source='https://coauthor.stanford.edu/',status='pending review')
raw=Path('data/fava/annotations.json').read_bytes()
f=json.loads(raw)
assert len(f)==460 and all(r['output'] and r['annotated'] for r in f)
report=dict(CoAuthor=stats,FAVA=dict(count=len(f),models=dict(collections.Counter(r['model'] for r in f)),sha256=hashlib.sha256(raw).hexdigest(),source='https://huggingface.co/datasets/fava-uw/fava-data/resolve/f4e40415d525b18bcb49ba241f26fd8e12eeb606/annotations.json',status='evaluation only'))
print(report)
Path('data/collection.json').write_text(json.dumps(report,indent=2))
