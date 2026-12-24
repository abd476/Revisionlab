"""Continue an existing IteraTeR LoRA on the frozen public research pilot."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from src.finetune import MODEL, REVISION, PREFIX
from src.review import digest
from src.revise import check

FILES = ['best/adapter_model.safetensors','best/adapter_config.json']
EXPECTED = json.loads((Path(__file__).resolve().parents[1]/'reports/review.json').read_text())['pilot_sha256']


def prepare(adapter, pilot, target):
    with zipfile.ZipFile(adapter) as old, zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as out:
        for item in FILES:
            out.writestr(item,old.read(item))
        out.write(pilot,'pilot.jsonl')


def validate(rows):
    if digest(rows)!=EXPECTED:
        raise ValueError('Unknown pilot data')
    train,dev=([r for r in rows if r['decision']==s] for s in ('train','dev'))
    if len(train)!=16 or len(dev)!=4:
        raise ValueError('Unexpected split')
    return train,dev


def run(bundle):
    import torch, peft, transformers
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, set_seed
    from peft import PeftModel
    if not torch.cuda.is_available():
        raise RuntimeError('Select a GPU runtime')
    root=Path(tempfile.mkdtemp())
    with zipfile.ZipFile(bundle) as z:
        train,dev=validate([json.loads(x) for x in z.read('pilot.jsonl').splitlines()])
        for item in FILES:
            z.extract(item,root)
    set_seed(42)
    out=root/'RevisionLab-Pilot'
    out.mkdir()
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    def load(path,fit):
        base=AutoModelForSeq2SeqLM.from_pretrained(MODEL,revision=REVISION,use_safetensors=True).cuda()
        return PeftModel.from_pretrained(base,path,is_trainable=fit)
    model=load(root/'best',True)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
    def epoch(rows,fit):
        model.train(fit)
        ids=torch.randperm(len(rows)).tolist() if fit else list(range(len(rows)))
        total=count=0
        for i in range(0,len(ids),2):
            batch=[rows[j] for j in ids[i:i+2]]
            b=tok([PREFIX+x['draft'] for x in batch],text_target=[x['revision'] for x in batch],
                  padding=True,return_tensors='pt').to('cuda')
            if max(b.input_ids.size(1),b.labels.size(1))>512:
                raise ValueError('Overlength pilot pair')
            b.labels[b.labels==tok.pad_token_id]=-100
            n=int((b.labels!=-100).sum())
            with torch.set_grad_enabled(fit):
                loss=model(**b,use_cache=False).loss
                if not torch.isfinite(loss):
                    raise ArithmeticError('Nonfinite loss')
                if fit:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    opt.step()
            total+=loss.item()*n
            count+=n
        return total/count
    def checks():
        model.eval()
        results=[]
        for x in dev:
            b=tok(PREFIX+x['draft'],return_tensors='pt').to('cuda')
            with torch.no_grad():
                y=model.generate(**b,max_new_tokens=512,num_beams=1)[0]
            text=tok.decode(y,skip_special_tokens=True)
            results.append(check(x['draft'],text)[1] if y[-1]==tok.eos_token_id else 'incomplete')
        return results
    best=epoch(dev,False)
    log=dict(model=MODEL,revision=REVISION,seed=42,lr=1e-4,batch=2,train=len(train),dev=len(dev),
             gpu=torch.cuda.get_device_name(),torch=torch.__version__,peft=peft.__version__,
             transformers=transformers.__version__,pilot_sha256=EXPECTED,
             parent_sha256=hashlib.sha256((root/FILES[0]).read_bytes()).hexdigest(),
             parent_dev=best,parent_checks=checks(),epochs=[],best_epoch=0)
    print('Starting',log['gpu'],best,flush=True)
    for e in range(1,4):
        tr,val=epoch(train,True),epoch(dev,False)
        log['epochs'].append(dict(epoch=e,train=tr,dev=val))
        print('Epoch',e,tr,val,flush=True)
        if val<best:
            best=val
            log['best_epoch']=e
            model.save_pretrained(out/'best',safe_serialization=True)
    model.save_pretrained(out/'last',safe_serialization=True)
    model=load(out/'best' if log['best_epoch'] else root/'best',False)
    log['reload_dev']=epoch(dev,False)
    log['selected_checks']=checks()
    if abs(log['reload_dev']-best)>1e-4:
        raise ValueError('Reload mismatch')
    (out/'metrics.json').write_text(json.dumps(log,indent=2))
    print('Verified',log['best_epoch'],log['reload_dev'],log['selected_checks'],flush=True)
    return shutil.make_archive(str(out),'zip',out)
