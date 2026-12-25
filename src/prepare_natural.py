"""Build a private training bundle from the two earlier local runs."""
import zipfile,json,hashlib,pathlib
import sys
p=pathlib.Path(sys.argv[1])
z=zipfile.ZipFile(p/'additional-data.zip')
def read(name):return list(map(json.loads,z.read(name+'.jsonl').splitlines()))
rows=read('coedit-train')
dev=read('coedit-validation')
bench=[x['draft'] for x in json.loads((p/'benchmark-reviewed.json').read_bytes())]+[
'The board made a decision to cancel the trip.',
'We are in the process of checking the figures.',
'It is necessary for visitors to sign in at reception.',
'I wanted to let you know that your order has shipped.',
'The report does not show that the program caused the decline.',
'Only 8 of the 20 volunteers returned on Monday.',
'The school may offer evening classes next year.',
'My dog sleeps under the desk.',
'We conducted a review of the proposed changes.',
'The storm caused a delay in the delivery of supplies.',
'The clinic has the ability to send reminders by email.',
'We need to make a payment before the end of the month.',
'Aisha called Sam after she left the office.',
'The kitchen closes at nine.',
'Please contact us if you require further assistance.',
'The results were similar, although the second trial was smaller.']
seen=[r[k] for r in dev for k in ('draft','revision')]
old=zipfile.ZipFile(p/'RevisionLab-Rewrite.zip')
seen.extend(r[k] for r in json.loads(old.read('examples.json')) for k in ('draft','revision'))
with zipfile.ZipFile(p/'natural-input.zip','w',zipfile.ZIP_DEFLATED) as o:
 o.write('reports/review.json')
 for f in sorted(pathlib.Path('src').glob('*.py')):o.write(f)
 for f in ['adapter/adapter_config.json','adapter/adapter_model.safetensors']:o.writestr(f,old.read(f))
 o.writestr('data.json',json.dumps([rows,dev,bench,seen]))
print(hashlib.sha256((p/'natural-input.zip').read_bytes()).hexdigest())
