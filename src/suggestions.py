"""Opt-in single-sentence suggestions. Reject changes outside a narrow edit list."""
import re
from src.rewrite import MODEL, REVISION, PROMPT, Meaning
from src.natural import choose

PROTECTED = re.compile(r'https?://|www\.|@|["“”\x60\[\]{}<>]|\d|\b(?:no|not|never|unless|before|after|only|might|may|could|should|would|must)\b|n[’\x27]t\b',re.I)
PATTERNS = (
    (r'\bconducted a review of\b','reviewed'),
    (r'\bcarried out an inspection of\b','inspected'),
    (r'\bmade a recommendation that\b','recommended that'),
    (r'\breached an agreement on\b','agreed on'),
    (r'\bwere given permission to\b','were allowed to'),
    (r'\bwas given permission to\b','was allowed to'),
    (r'\b(is|are|was|were)( currently)? in the process of ([a-z]+ing)\b',r'\1\2 \3'),
)


def filter_edit(draft, candidate, scores):
    if draft==candidate:
        return draft
    if len(scores)!=2 or not all(.98<=p<=1 for p in scores):
        return draft
    if PROTECTED.search(draft) or re.search(r'[.!?]\s|\n',draft):
        return draft
    if choose(draft,candidate)==candidate:
        return candidate
    for pattern,replacement in PATTERNS:
        match=re.search(pattern,draft)
        if match and match.start()>0 and candidate==re.sub(pattern,replacement,draft,count=1):
            return candidate
    return draft


class Editor:
    def __init__(self, adapter):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        from peft import PeftModel
        self.tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
        base=AutoModelForSeq2SeqLM.from_pretrained(MODEL,revision=REVISION,use_safetensors=True)
        self.model=PeftModel.from_pretrained(base,adapter,use_safetensors=True).cuda().eval()
        self.nli=Meaning()

    def revise(self,draft):
        import torch
        if not draft.strip() or PROTECTED.search(draft):
            return draft
        enc=self.tok(PROMPT+draft,return_tensors='pt')
        if enc.input_ids.shape[1]>512:
            return draft
        with torch.inference_mode():
            ids=self.model.generate(**enc.to('cuda'),num_beams=1,max_new_tokens=100)[0]
        if self.tok.eos_token_id not in ids:
            return draft
        candidate=self.tok.decode(ids,skip_special_tokens=True)
        return filter_edit(draft,candidate,self.nli.scores([(draft,candidate)])[0])
