"""Reproduce the public pilot selection. Requires exact frozen source order."""
import json
import hashlib
import re
from collections import Counter
from pathlib import Path
from difflib import SequenceMatcher
from src.revise import check
from src.collect import key

# Zero-based positions in the two concatenated snapshots. Verify digests before use.
CHOICES = {
    8: 'Move attribution without changing expected timing',
    125: 'Condense commemoration and retain the distinction between holidays',
    130: 'Reorder the closure account while retaining dates and causes',
    140: 'Shorten the process description while retaining the sequence',
    154: 'Front the date while retaining teams, player and award',
    158: 'Condense scheduling and preserve the postponement',
    238: 'Use parallel articles in the physical description',
    306: 'Split a long sentence without changing proportions',
    311: 'Explain the two optical effects more directly',
    319: 'Remove a redundant transition while preserving the quotation',
    339: 'Coordinate two descriptions without repeating the subject',
    342: 'Use an alternative standard past tense',
    351: 'Use a personal relative pronoun for parents',
    352: 'Standardize spelling of okay',
    426: 'Correct spelling of scholarships',
    454: 'Remove unnecessary article before mistrust',
    463: 'Remove an unnecessary transition',
    524: 'Correct the intended membership expression from apart to a part',
    574: 'Correct the parallel past participle',
    592: 'Correct spelling of government',
}
DEV = {158, 306, 454, 463}
REJECT = {
    21:'Drops Soviet and post-Soviet studies',23:'Adds an unsupported assertion about artistic support',
    136:'Removes publishers',168:'Retains incorrect definitions of bowling terms',
    197:'Changes a conciliatory disagreement into an accusation',
    205:'Invents motivation for the email',236:'Drops winter effects and cross-cultural adaptations',
    249:'Introduces late arrival and a stranger',302:'Adds health scares and strengthens frequency',
    307:'Introduces a movie and serum detail',308:'Introduces repeated words and attribution issues',
    382:'Replaces wrong with normal',490:'Reverses future and past',550:'Reverses good and bad',
    617:'Turns a sentence into a fragment',664:'Reverses more and less',
}
ROOT = Path('data')
SOURCES = ['beemo/candidates.jsonl','coauthor/interior.jsonl']


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def reason(i, r):
    a,b = r['draft'],r['revision']
    if i in REJECT:
        return 'exclude', REJECT[i]
    if 'generator' in r and not r['generator'].startswith(('mistralai/', 'HuggingFaceH4/zephyr-')):
        return 'hold', 'Outside pilot generator scope. Review upstream terms separately.'
    status = check(a,b)[1]
    if status != 'review':
        return 'exclude', status
    if i in CHOICES:
        return ('dev' if i in DEV else 'train'), CHOICES[i]
    if b.count('"')%2 or b.count('(')!=b.count(')'):
        return 'exclude','Unbalanced quotes or parentheses'
    if 'session' in r and (not b[0].isupper() or b[-1] not in '.?!'):
        return 'hold','Possible fragment or missing surrounding context'
    if re.findall(r'\b(?:more|less|always|every|can|should|will|would|few|each|most|almost|everybody|often|sometimes)\b',a,re.I)!=re.findall(r'\b(?:more|less|always|every|can|should|will|would|few|each|most|almost|everybody|often|sometimes)\b',b,re.I):
        return 'hold','Modal or scope changed'
    if SequenceMatcher(None,key(a).split(),key(b).split()).ratio()<.65:
        return 'hold','Substantial rewrite needs source comparison'
    return 'hold','Meaning, context or editorial benefit not established'


def audit(rows, groups):
    expected=Path('reports/review.sha256').read_text().strip()
    if len(rows)!=763 or digest(rows)!=expected:
        raise ValueError('Unexpected candidate snapshot')
    records=[]
    splits={s:set() for s in ('train','dev')}
    for i,r in enumerate(rows):
        status,why=reason(i,r)
        a,b=r['draft'],r['revision']
        rec=dict(index=i,id=r.get('pair_id') or f"{r['session']}:{r['event_index']}",
                 source='Beemo' if i<318 else 'CoAuthor',decision=status,reason=why,
                 draft=a,revision=b)
        records.append(rec)
        if status in splits:
            tags=splits[status]
            tags.update(('text',key(x)) for x in (a,b))
            if 'session' in r:
                worker,prompt=groups[r['session']]
                tags.update([('writer',worker),('task',prompt),('session',r['session'])])
            else:
                tags.add(('prompt',r['prompt_id']))
    if splits['train'] & splits['dev']:
        raise ValueError('Split overlap')
    return records


if __name__=='__main__':
    rows=[json.loads(line) for p in SOURCES for line in (ROOT/p).read_text(encoding='utf8').splitlines()]
    records=audit(rows,json.loads((ROOT/'groups.json').read_text()))
    for name,items in [('audit',records),('pilot',[r for r in records if r['decision'] in ('train','dev')])]:
        (ROOT/(name+'.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in items),encoding='utf8')
    report={s:dict(Counter(x['decision'] for x in records if x['source']==s)) for s in ['Beemo','CoAuthor']}
    report['pilot_sha256']=digest([r for r in records if r['decision'] in ('train','dev')])
    Path('reports/review.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
