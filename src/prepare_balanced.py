"""Build the local bundle for a fresh T4 instance."""
from pathlib import Path
import hashlib
import json
import sys
from zipfile import ZipFile, ZIP_DEFLATED

def prepare(folder):
    with ZipFile(folder/'Natural-collection.zip') as z:
        rows=list(map(json.loads,z.read('wiki-train.jsonl').splitlines()))
    tests=[r['draft'] for r in json.loads((folder/'Natural-comparison.json').read_bytes())]
    tests.extend([
        'We carried out an inspection of the emergency exits.',
        'The trustees made a decision to reopen the pool.',
        'At this point in time, the trail is closed.',
        'There is a possibility that the event will be postponed.',
        'Our volunteers are in the process of sorting donated books.',
        'Please let me know if you have any questions regarding the deposit.',
        'The battery has the ability to power three devices at once.',
        'The changes took effect on March 18, not March 8.',
        'The increase in demand led to a shortage of seats.',
        'In order to borrow equipment, bring your student card.',
        'They conducted a review of the safety guidelines.',
        'The twins live near the station.',
        'I am writing to inform you that we received your donation.',
        'Only one of the samples tested positive.',
        'The new treatment may help some patients, but the evidence is limited.',
        'Most members came to the meeting despite the snow.',
        'The invoice was approved by the director yesterday.',
        'The city has made plans to build a footbridge.',
        'Nina sent Luis the spreadsheet before he called.',
        'The technicians are currently in the process of repairing the printer.',
        'If you require assistance with the form, call the office.',
        'Although the price fell, demand did not increase.',
        'We have come to a decision to revise the policy.',
        'The author cites three sources [12] and questions their reliability.',
    ])
    path=folder/'balanced-input.zip'
    with ZipFile(folder/'Natural.zip') as old, ZipFile(path,'w',ZIP_DEFLATED) as out:
        dev=[r for r in json.loads(old.read('validation.json')) if r['decision']=='pass']
        for name in ['adapter/adapter_model.safetensors','adapter/adapter_config.json']:
            out.writestr(name,old.read(name))
        for name in ['balanced','natural','rewrite','pilot','review','revise','expand','finetune','collect','pairs']:
            out.write('src/'+name+'.py')
        out.write('reports/review.json')
        out.writestr('data.json',json.dumps([rows,dev,tests]))
    print(hashlib.sha256(path.read_bytes()).hexdigest())

if __name__=='__main__':
    prepare(Path(sys.argv[1]))
