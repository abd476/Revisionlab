"""Private checkpoint inference. Heuristic checks reduce risk but cannot verify facts."""
import re
import sys
from pathlib import Path
from src.finetune import PREFIX

LOCKS = {
    "reference": r'https?://\S+|\S+@\S+|\[[^\]]+\]|`[^`]+`|"[^"]+"|“[^”]+”',
    "number": r'[+−-]?[$£€]?\d+(?:[.,:/-]\d+)*(?:\s?(?:%|kg|mg|ml|km|cm|USD|PKR|hours?|days?|years?))?',
    "qualification": r"\b(?:no|never|not|cannot|without|may|might|must|could|possibly|probably|unlikely|likely|some|all|only|at least|at most|up to)\b|n['’]t\b",
}


def check(draft, candidate):
    if not candidate.strip() or not draft.strip():
        return draft, "empty"
    if not .65 <= len(candidate.split())/len(draft.split()) <= 1.4:
        return draft, "length"
    for label, pattern in LOCKS.items():
        if re.findall(pattern,draft,re.I) != re.findall(pattern,candidate,re.I):
            return draft, label
    return candidate, "review" if draft != candidate else "unchanged"


def revise(path, draft):
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True,
                                                 use_safetensors=True).eval()
    inputs = tokenizer(PREFIX+draft,return_tensors="pt")
    if inputs.input_ids.size(1)>512:
        return draft, "overlength"
    outputs = model.generate(**inputs, num_beams=3, max_new_tokens=512)
    if int(outputs[0,-1]) != tokenizer.eos_token_id:
        return draft, "incomplete"
    return check(draft,tokenizer.decode(outputs[0], skip_special_tokens=True))


if __name__ == "__main__":
    text, status = revise(Path(sys.argv[1]),sys.stdin.read().strip())
    print(status,file=sys.stderr)
    print(text)
