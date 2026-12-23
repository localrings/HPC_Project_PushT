"""Restore byte-identical D2 arrays from the compressed GitHub copies."""
from pathlib import Path
import gzip,hashlib,json
for name in ('D2-N','D2-PR'):
    p=Path('data',name+'.npz')
    expected=json.loads(p.with_suffix('.json').read_text())['sha']
    if not p.exists():
        raw=gzip.decompress(Path(str(p)+'.gz').read_bytes())
        assert hashlib.sha256(raw).hexdigest()==expected
        with p.open('xb') as f:f.write(raw)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
    print(name,'OK')
