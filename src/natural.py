"""Continue RevisionLab Rewrite and compare conservative editing with its parent."""
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import json
import random
import re
import shutil
import zipfile

from src.rewrite import MODEL, REVISION, PROMPT, Meaning, suggest, words, guard


def review(row, scores, blocked):
    a,b=row['draft'],row['revision']
    if min(scores)<0:
        return 'overlength'
    if min(scores)<0.95:
        return 'meaning_uncertain'
    if row['source']=='neutralize':
        return 'stance_risk'
    if any(tuple(words(x)) in blocked for x in (a,b)):
        return 'overlap'
    if not b[0].isupper() or b[-1] not in '.!?' or re.search(r'[<>{}|]|\s[,.?!]|\s{2,}',b):
        return 'format'
    if guard(a,b)!='pass' or not .72<=SequenceMatcher(None,words(a),words(b),autojunk=False).ratio():
        return 'large_edit'
    if row['source']=='coherence' and re.search(r'\b(because|therefore|so that|caused|thus)\b',b,re.I):
        return 'causal_risk'
    return 'pass'


def concise():
    subjects=['The team','The school','Our office','The library','The company','The committee','The council','The clinic','The bank','The museum','The editor','The manager']
    tasks=[('made a decision to','decided to'),('has the ability to','can'),('is in the process of preparing to','is preparing to'),('has made plans to','plans to'),('gave permission to the staff to','allowed the staff to')]
    verbs=['publish the results','change the schedule','extend the deadline','update the website','review the budget','open a new branch','hire an assistant','send a reminder','cancel the event','reduce the fees','offer training','repair the roof']
    for i,s in enumerate(subjects):
        for j,(old,new) in enumerate(tasks):
            for k in range(3):
                v=verbs[(i+j+k)%len(verbs)]
                yield dict(draft=f'{s} {old} {v}.',revision=f'{s} {new} {v}.',source='synthetic')


def safe(a,b):
    if guard(a,b)!='pass' or b[-1:]!=a[-1:] or not b[0].isupper():
        return False
    x,y=words(a),words(b)
    if len(y)>len(x) or min(len(x),len(y))<4:
        return False
    if set(x)==set(y) or len(x)==len(y) and x[0]!=y[0]:
        return False
    if any(t in x for t in ('not','never','unless','may','might','could','must','no')) or re.search(r'\d',a):
        return False
    if set(y)-set(x) and len(y)>=len(x):
        return False
    if len(set(y))<len(y) and (Counter(y)-Counter(x)).keys() & set(x):
        return False
    return SequenceMatcher(None,x,y,autojunk=False).ratio()>=.6


def select(model,tok,nli,drafts):
    import torch
    result=list(drafts)
    for start in range(0,len(drafts),8):
        batch=drafts[start:start+8]
        enc=tok([PROMPT+d for d in batch],padding=True,return_tensors='pt').to('cuda')
        if enc.input_ids.shape[1]>512:
            continue
        with torch.no_grad():
            ids=model.generate(**enc,num_beams=6,num_return_sequences=6,max_new_tokens=128,early_stopping=True)
        options=[]
        for j,b in enumerate(tok.batch_decode(ids,skip_special_tokens=True)):
            a=batch[j//6]
            if tok.eos_token_id in ids[j] and safe(a,b):
                options.append((start+j//6,a,b))
        best={}
        for (i,a,b),scores in zip(options,nli.scores([(a,b) for _,a,b in options])):
            if min(scores)<.97:
                continue
            score=min(scores)+.02*min(4,len(words(a))-len(words(b)))
            if score>best.get(i,0):
                best[i]=score
                result[i]=b
    return result


def run(folder):
    import torch
    from transformers import AutoModelForSeq2SeqLM,AutoTokenizer,set_seed
    from peft import PeftModel
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
    set_seed(42)
    folder=Path(folder)
    out=folder/'Natural'
    out.mkdir(exist_ok=True)
    rows,valid,bench,seen=json.loads((folder/'data.json').read_bytes())
    assert len(rows)==6310 and len(valid)==200
    blocked={tuple(words(x)) for x in seen+bench}
    nli=Meaning()
    print('Scoring both directions',len(rows),flush=True)
    scores=nli.scores([(r['draft'],r['revision']) for r in rows+valid])
    train,dev=[],[]
    for i,(r,s) in enumerate(zip(rows+valid,scores)):
        r.update(forward=s[0],reverse=s[1],decision=review(r,s,blocked if i<len(rows) else set()))
        if r['decision']=='pass':
            (train if i<len(rows) else dev).append(r)
    assert len(dev)>=5 and len(train)>=50
    (out/'review.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (out/'validation.json').write_text(json.dumps(valid))
    train.extend(r for r in concise() if all(tuple(words(r[k])) not in blocked for k in ('draft','revision')))
    for r in random.Random(42).sample(train,min(100,len(train))):
        train.append(dict(draft=r['revision'],revision=r['revision'],source='identity'))
    log=dict(gpu=torch.cuda.get_device_name(),review=dict(Counter(r['decision'] for r in rows)),train=dict(Counter(r['source'] for r in train)),dev=len(dev),epochs=[])
    print(log,flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    def load(path,fit=False):
        base=AutoModelForSeq2SeqLM.from_pretrained(MODEL,revision=REVISION,use_safetensors=True).cuda()
        return PeftModel.from_pretrained(base,path,is_trainable=fit)
    m=load(folder/'adapter',True)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.00025)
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
    results=dict(draft=bench,parent_raw=greedy(),parent_old=suggest(m,tok,nli,bench),parent_safe=select(m,tok,nli,bench))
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
    results.update(new_raw=greedy(),new_old=suggest(m,tok,nli,bench),new_safe=select(m,tok,nli,bench))
    (out/'comparison.json').write_text(json.dumps([dict(zip(results,vals)) for vals in zip(*results.values())],indent=2))
    (out/'metrics.json').write_text(json.dumps(log,indent=2))
    print('Verified',log['reload_loss'],flush=True)
    return shutil.make_archive(str(out),'zip',out)

# Optional post-run policy. Only accept generated text matching one local edit.
# This is deliberately narrower than the experimental six-beam selector.
EDITS = (
    (r'made a decision to', 'decided to'),
    (r'has made plans to', 'plans to'),
    (r'have made plans to', 'plan to'),
    (r'has the ability to', 'can'),
    (r'have the ability to', 'can'),
    (r'in the process of (?=[a-z]+ing\b)', ''),
    (r'in order to', 'to'),
    (r'at the present time', 'at present'),
    (r'regarding', 'about'),
    (r'I am', "I'm"),
    (r'we are', "we're"),
    (r'there is a possibility that', 'it is possible that'),
    (r'if you require', 'if you need'),
)


def choose(draft, *candidates):
    """Keep only a model-proposed single phrase edit outside protected contexts."""
    if re.search(r'["“”`]|https?://|\d|\b(not|never|unless|might|may|could|must)\b',draft,re.I):
        return draft
    for pattern,replacement in EDITS:
        for m in re.finditer(r'\b'+pattern+r'\b',draft,re.I):
            change=replacement
            if m.start()==0:
                change=change[:1].upper()+change[1:]
            expected=draft[:m.start()]+change+draft[m.end():]
            if expected in candidates and guard(draft,expected)=='pass':
                return expected
    return draft


def edit(model,tok,nli,drafts):
    """Run on short English sentences with a loaded CUDA adapter and Meaning."""
    import torch
    model.eval()
    output=list(drafts)
    for start in range(0,len(drafts),8):
        batch=drafts[start:start+8]
        x=tok([PROMPT+d for d in batch],padding=True,return_tensors='pt').to('cuda')
        if x.input_ids.shape[1]>512:
            continue
        with torch.inference_mode():
            raw=tok.batch_decode(model.generate(**x,num_beams=1,max_new_tokens=100),skip_special_tokens=True)
        alt=suggest(model,tok,nli,batch)
        for j,(a,b,c) in enumerate(zip(batch,raw,alt)):
            output[start+j]=choose(a,b,c)
    return output
