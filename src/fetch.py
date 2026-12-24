"""Fetch research inputs, verifying bytes before using them."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path('data/raw')
if __name__ == '__main__':
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, spec in json.loads(Path('sources.json').read_text()).items():
        path = ROOT / name
        blob = path.read_bytes() if path.exists() else urlopen(spec['url'], timeout=180).read()
        if hashlib.sha256(blob).hexdigest() != spec['sha256']:
            raise ValueError(f'Unexpected bytes in {name}. Inspect the source before updating.')
        if not path.exists():
            path.write_bytes(blob)
        print('verified', name)
