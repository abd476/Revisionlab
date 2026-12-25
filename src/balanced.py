"""Continue Natural on high-confidence sentence splits and concise rewrites."""
from collections import Counter
from pathlib import Path
import json
import random
import re
import shutil

from src.rewrite import MODEL, REVISION, PROMPT, Meaning, words, guard
from src.natural import choose, concise


def screen(row, scores):
    a,b=row['draft'],row['revision']
    if min(scores)<0:
        return 'overlength'
    if min(scores)<.975:
        return 'meaning_uncertain'
    if guard(a,b)!='pass' or re.search(r' - | ,| [.]|--|  ',a+b):
        return 'format'
    if a.count('.')!=1 or b.count('.')!=2 or not re.search(r'\. [A-Z]',b):
        return 'boundary'
    if set(re.findall(r'\b[A-Z][a-zA-Z]+',a)) - set(re.findall(r'\b[A-Z][a-zA-Z]+',b)):
        return 'entity'
    allowed=set('a an the he she it they this these that which who and is was were are has have also his her its their there'.split())
    if (set(words(a))^set(words(b)))-allowed:
        return 'content'
    return 'eligible'


def examples():
    yield from concise()
    objects=['the draft','the contract','the newsletter','the plan','your file','the proposal','the document','the paper','the budget','the schedule','your request','the application','the agreement','the summary','the list','the order','the record','your letter','the invoice','the report']
    actions=['review','update','check','revise','edit','discuss','process','publish','prepare','submit']
    for i,obj in enumerate(objects):
        for j in range(4):
            verb=actions[(i+j)%len(actions)]
            ing=verb.removesuffix('e')+('t' if verb=='submit' else '')+'ing'
            subject=['We','They','The editors','Our colleagues'][j]
            task=verb+' '+obj
            for a,b in [
                ('are in the process of '+ing,'are '+ing),
                ('have made plans to '+verb,'plan to '+verb),
                ('made a decision to '+verb,'decided to '+verb),
                ('have the ability to '+verb,'can '+verb),
                ('are currently in the process of '+ing,'are currently '+ing),
            ]:
                yield dict(source='style',draft=f'{subject} {a} {obj}.',revision=f'{subject} {b} {obj}.')
            for a,b in [
                ('In order to','To'),
                ('If you require help to','If you need help to'),
            ]:
                tail=f' {task}, contact our office.'
                yield dict(source='style',draft=a+tail,revision=b+tail)
        for a,b in [
            ('We conducted a review of','We reviewed'),
            ('Please let me know if you have any questions regarding','Please let me know if you have any questions about'),
            ('I am writing to inform you that we received','We received'),
            ('We are currently conducting a review of','We are currently reviewing'),
            ('The team carried out an inspection of','The team inspected'),
            ('At the present time, we are reviewing','We are currently reviewing'),
            ('There is a possibility that we will revise','We may revise'),
            ('We have come to a decision to revise','We have decided to revise'),
        ]:
            yield dict(source='style',draft=a+' '+obj+'.',revision=b+' '+obj+'.')


def run(folder):
    import torch,peft,transformers
    from transformers import AutoModelForSeq2SeqLM,AutoTokenizer,set_seed
    from peft import PeftModel
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
    set_seed(42)
    folder=Path(folder)
    out=folder/'Balanced'
    out.mkdir(exist_ok=True)
    rows,dev,bench=json.loads((folder/'data.json').read_bytes())
    assert len(rows)==7964 and len(dev)==72 and len(bench)==80
    blocked={tuple(words(x)) for x in bench+[r[k] for r in dev for k in ('draft','revision')]}
    nli=Meaning()
    print('Scoring',len(rows),torch.cuda.get_device_name(),flush=True)
    scores=nli.scores([(r['draft'],r['revision']) for r in rows])
    pool=[]
    for r,s in zip(rows,scores,strict=True):
        r.update(forward=s[0],reverse=s[1],decision=screen(r,s),source='wiki')
        if r['decision']=='eligible':
            pool.append(r)
    rng=random.Random(42)
    rng.shuffle(pool)
    train=[]
    for r in list(examples())+pool:
        keys=[tuple(words(r[k])) for k in ('draft','revision')]
        if any(k in blocked for k in keys):
            r['decision']='overlap'
            continue
        if r['source']=='wiki' and sum(t['source']=='wiki' for t in train)>=700:
            r['decision']='reserve'
            continue
        r['decision']='train'
        blocked.update(keys)
        train.append(r)
    (out/'review.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    log=dict(gpu=torch.cuda.get_device_name(),seed=42,peft=peft.__version__,torch=torch.__version__,transformers=transformers.__version__,review=dict(Counter(r['decision'] for r in rows)),train=dict(Counter(r['source'] for r in train)),dev=len(dev),epochs=[])
    print(log,flush=True)
    return fit(folder,out,train,dev,bench,log)


def fit(folder,out,train,dev,bench,log,lr=.00035,meaning=None):
    import torch
    from transformers import AutoModelForSeq2SeqLM,AutoTokenizer
    from peft import PeftModel
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    def load(path,fit=False):
        base=AutoModelForSeq2SeqLM.from_pretrained(MODEL,revision=REVISION,use_safetensors=True).cuda()
        return PeftModel.from_pretrained(base,path,is_trainable=fit)
    m=load(folder/'adapter',True)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=lr)
    def epoch(data,fit=False):
        m.train(fit)
        total=count=0
        if fit:
            random.shuffle(data)
        for i in range(0,len(data),16):
            part=data[i:i+16]
            x=tok([PROMPT+r['draft'] for r in part],padding=True,return_tensors='pt').to('cuda')
            y=tok(text_target=[r['revision'] for r in part],padding=True,return_tensors='pt').input_ids.cuda()
            y[y==tok.pad_token_id]=-100
            with torch.set_grad_enabled(fit):
                loss=m(**x,labels=y,use_cache=False).loss
                assert torch.isfinite(loss)
                if fit:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                    opt.step()
            n=int((y!=-100).sum())
            total+=loss.item()*n
            count+=n
        return total/count
    def greedy():
        m.eval()
        with torch.no_grad():
            x=tok([PROMPT+d for d in bench],padding=True,return_tensors='pt').to('cuda')
            return tok.batch_decode(m.generate(**x,max_new_tokens=100,num_beams=1),skip_special_tokens=True)
    log['parent_loss']=epoch(dev)
    def predict(tag):
        raw=greedy()
        result={tag+'_raw':raw,tag+'_edit':[choose(a,b) for a,b in zip(bench,raw)]}
        if meaning is not None:
            from src.suggestions import filter_edit
            scores=meaning.scores(list(zip(bench,raw)))
            result[tag+'_nli']=scores
            result[tag+'_filtered']=[filter_edit(a,b,s) for a,b,s in zip(bench,raw,scores)]
        return result
    results=dict(draft=bench,**predict('parent'))
    best=float('inf')
    for e in range(1,4):
        t,v=epoch(train,True),epoch(dev)
        print('Epoch',e,t,v,flush=True)
        log['epochs'].append([t,v])
        if v<best:
            best=v
            log['selected_epoch']=e
            m.save_pretrained(out/'adapter',safe_serialization=True)
    m=load(out/'adapter')
    log['reload_loss']=epoch(dev)
    assert abs(log['reload_loss']-best)<1e-4
    results.update(predict('new'))
    (out/'comparison.json').write_text(json.dumps([dict(zip(results,vals)) for vals in zip(*results.values())],indent=2))
    (out/'metrics.json').write_text(json.dumps(log,indent=2))
    print('Verified',log['reload_loss'],flush=True)
    return shutil.make_archive(str(out),'zip',out)
