"""Model-assisted review, edit-weighted LoRA training and conservative decoding."""
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import hashlib
import json
import shutil
import tempfile
import zipfile

from src.expand import guard, words
from src.finetune import MODEL, REVISION, PREFIX
from src.pilot import FILES

NLI='cross-encoder/nli-MiniLM2-L6-H768'
NLI_REV='b95119ce93d3e065de6214e38cd4a97b0f2f2c6d'
PROMPT='Paraphrase this sentence in natural English. Preserve the facts and meaning: '
SNAPSHOT='8e5e20130137d13d58fe492258b73978fdd6374eab11810b4e7ee66d23cda681'
PARENT='fb0aecc990965df5cfbe883c1ecb189ff6bb7a0d20ebe21cc3f18c9215c4c026'


def decide(r,p,q):
    if p<0 or q<0:
        return 'overlength'
    if r['guard']!='pass':
        return r['guard']
    if r['role'].endswith('_hold'):
        return r['role']
    if min(p,q)<.85:
        return 'meaning_unconfirmed'
    if max(len(words(r[k])) for k in ('draft','revision'))>100:
        return 'long_context'
    return 'research_train'


def weights(a,b):
    result=[3.0]*len(b)
    for _,j,n in SequenceMatcher(None,a,b,autojunk=False).get_matching_blocks():
        result[j:j+n]=[1.0]*n
    return result


class Meaning:
    def __init__(self):
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        self.tok=AutoTokenizer.from_pretrained(NLI,revision=NLI_REV)
        self.model=AutoModelForSequenceClassification.from_pretrained(NLI,revision=NLI_REV,use_safetensors=True).cuda().eval()
        if self.model.config.id2label[1].lower()!='entailment':
            raise ValueError('Unexpected label order')

    def scores(self,pairs):
        import torch
        results=[[-1.,-1.] for _ in pairs]
        ordered=sorted(range(len(pairs)),key=lambda i:sum(map(len,pairs[i])))
        with torch.inference_mode():
            for start in range(0,len(ordered),16):
                ids=ordered[start:start+16]
                inputs=[xy for i in ids for xy in [pairs[i],pairs[i][::-1]]]
                a,b=zip(*inputs)
                enc=self.tok(list(a),list(b),padding=True,return_tensors='pt')
                ok=enc.attention_mask.sum(1)<=512
                if not ok.any():
                    continue
                batch={k:v[ok,:512].cuda() for k,v in enc.items()}
                probs=self.model(**batch).logits.float().softmax(-1)[:,1].tolist()
                for k,p in zip(ok.nonzero().flatten().tolist(),probs):
                    results[ids[k//2]][k%2]=p
        return results


def suggest(model,tok,nli,drafts):
    """Return review candidates only. Fall back to the input on failed checks."""
    import torch
    model.eval()
    answers=list(drafts)
    for start in range(0,len(drafts),8):
        part=drafts[start:start+8]
        ins=tok([PROMPT+x for x in part],padding=True,return_tensors='pt').to('cuda')
        if ins.input_ids.shape[1]>512:
            continue
        with torch.no_grad():
            outputs=model.generate(**ins,num_beams=5,num_return_sequences=5,
                                   max_new_tokens=min(256,ins.input_ids.shape[1]*2+12),early_stopping=True)
        options=[]
        for j,(ids,b) in enumerate(zip(outputs,tok.batch_decode(outputs,skip_special_tokens=True))):
            a=part[j//5]
            if tok.eos_token_id not in ids or guard(a,b)!='pass':
                continue
            if len(words(b))!=len(set(words(b))) and any(t>=3 for t in Counter(zip(words(b),words(b)[1:])).values()):
                continue
            options.append((j//5,a,b))
        chosen=set()
        for (i,a,b),score in zip(options,nli.scores([(a,b) for i,a,b in options])):
            if i not in chosen and min(score)>=.90:
                answers[start+i]=b
                chosen.add(i)
    return answers


def run(bundle):
    import torch,peft,transformers
    from peft import PeftModel
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM,set_seed
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required')
    set_seed(42)
    root=Path(tempfile.mkdtemp())
    out=root/'RevisionLab-Rewrite'
    out.mkdir()
    with zipfile.ZipFile(bundle) as z:
        raw=z.read('rows.json')
        if hashlib.sha256(raw).hexdigest()!=SNAPSHOT or hashlib.sha256(z.read(FILES[0])).hexdigest()!=PARENT:
            raise ValueError('Bundle mismatch')
        rows=json.loads(raw)
        for item in FILES:
            z.extract(item,root)
    print('Reviewing',len(rows),'rows on',torch.cuda.get_device_name(),flush=True)
    nli=Meaning()
    scores=nli.scores([(r['draft'],r['revision']) for r in rows])
    training,dev,extra,audit=[],[],[],[]
    for r,(p,q) in zip(rows,scores):
        decision=decide(r,p,q)
        if r['role']=='dev':
            dev.append(r)
        elif r['role']=='eval':
            if decision=='research_train' and len(extra)<32:
                extra.append(r)
        else:
            if decision=='research_train':
                training.append(r)
            if r['role']!='extra':
                audit.append(dict(**r,forward=p,reverse=q,decision=decision))
    assert len(audit)==854 and len(dev)==4 and len(extra)>=12
    (out/'decisions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in audit))
    (out/'train_ids.json').write_text(json.dumps([r['id'] for r in training]))
    evaluation=dev+extra
    train_text={tuple(words(x[k])) for x in training for k in ('draft','revision')}
    training=[x for x in training if all(tuple(words(x[k])) not in {tuple(words(e[t])) for e in evaluation for t in ('draft','revision')} for k in ('draft','revision'))]
    (out/'train_ids.json').write_text(json.dumps([r['id'] for r in training]))
    log=dict(parent=PARENT,snapshot=SNAPSHOT,review=dict(Counter(x['decision'] for x in audit)),
             sources=dict(Counter(r['source'] for r in training)),train=len(training),dev=len(evaluation),
             seed=42,torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,
             gpu=torch.cuda.get_device_name(),epochs=[],prompt=PROMPT,nli=NLI,nli_revision=NLI_REV)
    print('Review',log['review'],'Training',log['sources'],'dev',len(evaluation),flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    def load(path,fit):
        base=AutoModelForSeq2SeqLM.from_pretrained(MODEL,revision=REVISION,use_safetensors=True).cuda()
        return PeftModel.from_pretrained(base,path,is_trainable=fit)
    model=load(root/'best',True)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.00045)
    drafts=[r['draft'] for r in evaluation]
    def greedy(prefix):
        model.eval()
        result=[]
        with torch.no_grad():
            for i in range(0,len(drafts),8):
                b=tok([prefix+x for x in drafts[i:i+8]],return_tensors='pt',padding=True).to('cuda')
                result+=tok.batch_decode(model.generate(**b,max_new_tokens=192,num_beams=1),skip_special_tokens=True)
        return result
    parent=greedy(PREFIX)
    prompted=greedy(PROMPT)
    def epoch(samples,fit):
        model.train(fit)
        ids=torch.randperm(len(samples)).tolist() if fit else list(range(len(samples)))
        total=count=0
        for i in range(0,len(ids),16):
            batch=[samples[j] for j in ids[i:i+16]]
            b=tok([PROMPT+r['draft'] for r in batch],padding=True,return_tensors='pt')
            y=tok(text_target=[r['revision'] for r in batch],padding=True,return_tensors='pt').input_ids
            if max(y.shape[1],b.input_ids.shape[1])>512:
                raise ValueError('Sequence too long')
            w=torch.tensor([weights(a,b) for a,b in zip(b.input_ids.tolist(),y.tolist())]).cuda()
            labels=y.masked_fill(y==tok.pad_token_id,-100).cuda()
            with torch.set_grad_enabled(fit):
                output=model(**b.to('cuda'),labels=labels,use_cache=False)
                if fit:
                    logits=output.logits
                    loss=torch.nn.functional.cross_entropy(logits.transpose(1,2),labels,reduction='none')
                    loss=(loss*w).sum()/w[labels!=-100].sum()
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite loss')
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    opt.step()
            n=int((labels!=-100).sum())
            total+=output.loss.item()*n
            count+=n
        return total/count
    log['parent_prompted_loss']=epoch(evaluation,False)
    best=float('inf')
    for e in range(1,4):
        tr,va=epoch(training,True),epoch(evaluation,False)
        log['epochs'].append(dict(epoch=e,train=tr,dev=va))
        print('Epoch',e,tr,va,flush=True)
        if va<best:
            best=va
            log['selected_epoch']=e
            model.save_pretrained(out/'adapter',safe_serialization=True)
    model=load(out/'adapter',False)
    log['reload_loss']=epoch(evaluation,False)
    if abs(log['reload_loss']-best)>1e-4:
        raise ValueError('Reload mismatch')
    generated=greedy(PROMPT)
    guarded=suggest(model,tok,nli,drafts)
    for name,outputs in [('parent',parent),('prompt_only',prompted),('trained',generated),('guarded',guarded)]:
        log[name+'_changes']=[sum(words(a)!=words(b) for a,b in zip(drafts[s],outputs[s])) for s in (slice(4),slice(4,None))]
        for r,x in zip(evaluation,outputs):
            r[name]=x
    (out/'examples.json').write_text(json.dumps(evaluation,indent=2))
    (out/'metrics.json').write_text(json.dumps(log,indent=2))
    print('Reloaded',log['reload_loss'],'changes',log['guarded_changes'],flush=True)
    return shutil.make_archive(str(out),'zip',out)
