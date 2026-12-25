"""Private local inference. Load the base only once and switch approved adapters."""
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from src.rewrite import MODEL, REVISION, NLI, NLI_REV, PROMPT
from src.suggestions import filter_edit, PROTECTED

ROOT=Path(__file__).resolve().parents[1]
STORE=ROOT/'models'
NAMES=('Balanced','Replay')


def install(folder):
    for name in NAMES:
        archive=folder/(name+'-adapter.zip')
        if not archive.exists():
            continue
        with ZipFile(archive) as z:
            expected=json.loads((ROOT/'reports'/(name.lower()+'.json')).read_bytes())['adapter_sha256']
            if hashlib.sha256(z.read('adapter/adapter_model.safetensors')).hexdigest()!=expected:
                raise ValueError('Unrecognized adapter')
            for f in ['adapter/adapter_config.json','adapter/adapter_model.safetensors']:
                z.extract(f,STORE/name)
        print('Installed',name)


def parts(text):
    # Keep separators exactly. Treat a line containing quotes or citations as a unit.
    for line in re.split(r'(\r?\n)',text):
        if PROTECTED.search(line):
            yield line
        else:
            yield from re.split(r'(?<=[.!?])(\s+)',line)


class LocalModel:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer,AutoModelForSeq2SeqLM,AutoModelForSequenceClassification
        from peft import PeftModel
        torch.set_num_threads(min(4,torch.get_num_threads()))
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.names=[n for n in NAMES if (STORE/n/'adapter/adapter_model.safetensors').is_file()]
        if not self.names:
            raise RuntimeError('Install a trusted adapter with python -m src.local_model PRIVATE_DIR')
        def location(d,name,rev):
            if (STORE/d/'model.safetensors').exists():
                return dict(pretrained_model_name_or_path=str(STORE/d),local_files_only=True)
            return dict(pretrained_model_name_or_path=name,revision=rev)
        base=location('base',MODEL,REVISION)
        nli=location('nli',NLI,NLI_REV)
        self.tok=AutoTokenizer.from_pretrained(**base)
        self.nt=AutoTokenizer.from_pretrained(**nli)
        self.nli=AutoModelForSequenceClassification.from_pretrained(**nli,use_safetensors=True).to(self.device).eval()
        if self.nli.config.id2label[1].lower()!='entailment':
            raise ValueError('Unexpected NLI labels')
        model=AutoModelForSeq2SeqLM.from_pretrained(**base,use_safetensors=True)
        for i,name in enumerate(self.names):
            folder=str(STORE/name/'adapter')
            if i==0:
                model=PeftModel.from_pretrained(model,folder,adapter_name=name,local_files_only=True)
            else:
                model.load_adapter(folder,adapter_name=name,local_files_only=True)
        self.model=model.to(self.device).eval()

    def sentence(self,a):
        if PROTECTED.search(a):
            return a,'protected'
        import torch
        x=self.tok(PROMPT+a,return_tensors='pt').to(self.device)
        if x.input_ids.size(1)>256:
            return a,'too_long'
        with torch.inference_mode():
            ids=self.model.generate(**x,num_beams=1,max_new_tokens=100)[0]
            if self.tok.eos_token_id not in ids:
                return a,'withheld'
            b=self.tok.decode(ids,skip_special_tokens=True)
            if a==b:
                return a,'unchanged'
            pair=self.nt([a,b],[b,a],padding=True,return_tensors='pt').to(self.device)
            if pair.input_ids.size(1)>512:
                return a,'withheld'
            scores=self.nli(**pair).logits.softmax(-1)[:,1].tolist()
            result=filter_edit(a,b,scores)
            return result,'suggestion' if result!=a else 'withheld'

    def revise(self,text,name):
        self.model.set_adapter(name)
        self.model.eval()
        chunks=list(parts(text))
        if sum(bool(x.strip()) for x in chunks)>20:
            raise ValueError('Use up to 20 sentences per request.')
        result=[]
        for chunk in chunks:
            if not chunk:
                continue
            a=chunk.strip()
            if not a:
                result.append(dict(original=chunk,revision=chunk,status='spacing'))
                continue
            b,status=self.sentence(a)
            result.append(dict(original=chunk,revision=chunk.replace(a,b,1),status=status))
        return result


if __name__=='__main__':
    import sys
    install(Path(sys.argv[1]))
