"""Review the next WikiSplit shard and replay prior edits to retain grammar."""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from src.balanced import examples, fit, screen
from src.rewrite import Meaning, words


def prepare(folder):
    with ZipFile(folder/'WikiSplit-next.zip') as z:
        rows=list(map(json.loads,z.read('wiki-next.jsonl').splitlines()))
    with ZipFile(folder/'Natural.zip') as z:
        dev=[r for r in json.loads(z.read('validation.json')) if r['decision']=='pass']
        replay=[r for r in map(json.loads,z.read('review.jsonl').splitlines())
                if r['decision']=='pass' and r['source']=='gec']
    bench=[r['draft'] for r in json.loads((folder/'Balanced-comparison.json').read_bytes())]
    bench.extend([
        'The teachers are in the process of grading papers.',
        'We conducted a review of the hiring process.',
        'The museum made a decision to extend its opening hours.',
        'If you require assistance, please ask a member of staff.',
        'The student were waiting outside the classroom.',
        'My brother has lived in Cairo since 2018.',
        'The choir sang twice, although the audience asked for another song.',
        'The director gave us permission to leave early.',
        'The organizers have made plans to move the concert indoors.',
        'The survey cannot prove that sleep affects grades.',
        'I would appreciate it if you could send me the receipt.',
        'The technicians performed an inspection of the wiring.',
        'She has finished the report yesterday.',
        'Every employee must complete the form before Friday.',
        'The garden is closed because of the heavy rain.',
        'In order to register, fill out the form below.',
        'The proposal was rejected by a narrow majority.',
        'The company reported a decline in revenue but did not disclose its losses.',
        'I am writing to inform you that we received your invitation.',
        'It was the first time I had seen snow.',
        'The board reached an agreement on the final budget.',
        'The puppy slept on the sofa while the cat hid under the bed.',
        'Our engineers are currently in the process of testing the software.',
        'I have a question regarding my reservation.',
    ])
    path=folder/'replay-input.zip'
    with ZipFile(folder/'Balanced.zip') as old, ZipFile(path,'w',ZIP_DEFLATED) as out:
        for name in ['adapter/adapter_model.safetensors','adapter/adapter_config.json']:
            out.writestr(name,old.read(name))
        for name in ['replay','suggestions','balanced','natural','rewrite','pilot','review','revise','expand','finetune','collect','pairs']:
            out.write('src/'+name+'.py')
        out.write('reports/review.json')
        out.writestr('data.json',json.dumps([rows,dev,bench,replay]))
    print(hashlib.sha256(path.read_bytes()).hexdigest())


def select(rows,replay,blocked):
    rng=random.Random(42)
    wiki=[r for r in rows if r['decision']=='eligible']
    style=list(examples())
    train=[]
    for group,limit in [(replay,1800),(style,600),(wiki,450)]:
        rng.shuffle(group)
        added=0
        for r in group:
            keys=[tuple(words(r[k])) for k in ('draft','revision')]
            if any(k in blocked for k in keys):
                r['decision']='overlap'
            elif added>=limit:
                r['decision']='reserve'
            else:
                blocked.update(keys)
                r['decision']='train'
                train.append(r)
                added+=1
    return train


def run(folder):
    import torch,peft,transformers
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
    transformers.set_seed(42)
    folder=Path(folder)
    out=folder/'Replay'
    out.mkdir(exist_ok=True)
    rows,dev,bench,replay=json.loads((folder/'data.json').read_bytes())
    assert len(rows)==23635 and len(dev)==72 and len(bench)==128
    blocked={tuple(words(x)) for x in bench+[r[k] for r in dev for k in ('draft','revision')]}
    nli=Meaning()
    for i in range(0,len(rows),2000):
        batch=rows[i:i+2000]
        scores=nli.scores([(r['draft'],r['revision']) for r in batch])
        for r,s in zip(batch,scores,strict=True):
            r.update(forward=s[0],reverse=s[1],decision=screen(r,s),source='wiki')
        print('Reviewed',i+len(batch),flush=True)
    train=select(rows,replay,blocked)
    (out/'review.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (out/'train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in train))
    log=dict(gpu=torch.cuda.get_device_name(),seed=42,lr=.00016,peft=peft.__version__,torch=torch.__version__,transformers=transformers.__version__,review=dict(Counter(r['decision'] for r in rows)),train=dict(Counter(r['source'] for r in train)),dev=len(dev),epochs=[])
    print(log,flush=True)
    return fit(folder,out,train,dev,bench,log,lr=log['lr'],meaning=nli)


if __name__=='__main__':
    prepare(Path(sys.argv[1]))
