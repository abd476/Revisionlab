import pyarrow.parquet as pq
from src.score import score
from src.editor import suggest
import json
from pathlib import Path

rows=pq.read_table('data/raw/document.parquet').to_pylist()
texts=[x['data'][0]['text'] for x in rows if x['metadata']['human_only']]
rules=json.loads(Path('models/editor.json').read_text())
out=dict(human_only=len(texts),flagged=sum(score(t)>=.5 for t in texts),
         edited=sum(suggest(t,rules)!=t for t in texts))
print(out)
Path('reports/controls.json').write_text(json.dumps(out,indent=2))
