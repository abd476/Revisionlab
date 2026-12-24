"""Collect separate noncommercial evaluation material without publishing source text."""
import json
import subprocess
from pathlib import Path
from src.collect import key

SETS = {
 'jfleg': ('https://github.com/keisks/jfleg.git','ee06ff806a208aba815ac45313f4e750a48330a5',('dev','test'),4),
 'asset': ('https://github.com/facebookresearch/asset.git','9d659040d0d8942dbc4cd65cf357563b43fd9ab4',('valid','test'),10)
}


def collect():
    root=Path('data')
    root.mkdir(exist_ok=True)
    report={}
    for name,(url,rev,splits,count) in SETS.items():
        folder=root/name
        if not folder.exists():
            subprocess.run(['git','clone','--no-checkout',url,str(folder)],check=True)
        report[name]=dict(source=url,commit=rev,splits={})
        def lines(path):
            return subprocess.check_output(['git','-C',str(folder),'show',rev+':'+path]).decode('utf8').splitlines()
        for split in splits:
            prefix=f'{split}/{split}' if name=='jfleg' else f'dataset/asset.{split}'
            src=lines(prefix+('.src' if name=='jfleg' else '.orig'))
            refs=[lines(prefix+('.ref' if name=='jfleg' else '.simp.')+str(i)) for i in range(count)]
            rows=[]
            for draft,*targets in zip(src,*refs,strict=True):
                if draft.strip() and all(t.strip() for t in targets):
                    rows.append(dict(draft=draft,references=targets))
            with (root/f'{name}-{split}.jsonl').open('w',encoding='utf8') as out:
                for r in rows:
                    out.write(json.dumps(r)+'\n')
            report[name]['splits'][split]=dict(raw=len(src),complete=len(rows),
                 distinct_sources=len({key(r['draft']) for r in rows}),references_per_source=count)
    Path('reports').mkdir(exist_ok=True)
    Path('reports/evaluation_sources.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    print(collect())
