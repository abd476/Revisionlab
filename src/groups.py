"""Build only the group keys needed to check the public experiment."""
import hashlib
import json
from pathlib import Path


def main():
    import openpyxl
    workbook=openpyxl.load_workbook('data/meta.xlsx',read_only=True)
    groups={}
    for name in ('Metadata (creative)','Metadata (argumentative)'):
        rows=iter(workbook[name].values)
        if tuple(next(rows)[1:4])!=('worker_id','session_id','prompt_code'):
            raise ValueError('Metadata schema changed')
        for row in rows:
            if row[1] and row[2] and row[3]:
                groups[row[2]]=[hashlib.sha256(str(row[1]).encode()).hexdigest(),row[3]]
    Path('data/groups.json').write_text(json.dumps(groups))

if __name__=='__main__':
    main()
