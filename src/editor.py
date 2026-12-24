"""Learn short, reviewable English substitutions from closely aligned pairs."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
import re
from pathlib import Path

def fit(pairs):
    votes = defaultdict(Counter)
    for source, target in pairs:
        a, b = source.split(), target.split()
        if not (6 <= len(a) <= 60 and .65 <= len(b)/len(a) <= 1.35):
            continue
        if len(set(a) & set(b)) < .6*len(set(a)):
            continue
        for tag,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
            if tag != 'replace' or max(j-i,l-k)>3:
                continue
            old,new = ' '.join(a[i:j]),' '.join(b[k:l])
            if len(old)>len(new) and re.fullmatch('[a-z ]+',old+new):
                votes[old][new]+=1
    rules={}
    for old,options in votes.items():
        new,n=options.most_common(1)[0]
        if n>=8 and n>=.6*options.total():
            rules[old]=[new,n]
    return rules

def suggest(text,rules):
    matches = []
    for m in re.finditer(r'\b[a-z]+\b',text):
        for span in re.finditer(r'[a-z]+\b',text[m.start():m.start()+100]):
            key=text[m.start():m.start()+span.end()]
            if key.count(' ')>2:
                break
            if key in rules:
                matches.append((len(key),m.start(),key))
    for _,i,key in sorted(matches, key=lambda t:(-t[0],t[1])):
        if text.startswith(key,i):
            return text[:i]+rules[key][0]+text[i+len(key):]
    return text

if __name__=='__main__':
    import sys
    print(suggest(' '.join(sys.argv[1:]),json.loads(Path('models/editor.json').read_text())))
