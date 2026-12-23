import json,hashlib,numpy as np
from pathlib import Path
from frozen.env import PushTEnv
p=json.load(open('seeds/pools.json'))
v5=Path('../PushT_V5_Overnight')
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
for d in ['D1','D2-N','D2-PR']:
 f=Path('data',d+'.npz')
 assert sha(f)==json.load(open(f.with_suffix('.json')))['sha']==sha(v5/f)
 z=np.load(f);assert 'rgb' not in z
 print(d,len(z['action']),flush=True)
 for k in ['split_id','timestep','edge_class','action','observation','episode_id','group']:
  if d=='D1':continue
  b=np.load('data/D1.npz')[k];assert np.array_equal(z[k][:len(b)],b)
z=np.load('data/D1.npz')
def key(s):return tuple(np.round(np.asarray(s,float),3))
seen=set(map(key,z['observation'][z['timestep']==0]))
def check(seed,legacy=True):
 e=PushTEnv(legacy=legacy);e.seed(seed);s=e.reset()
 a=key([*s[:4],np.cos(s[4]),np.sin(s[4])]);assert a not in seen,seed;seen.add(a)
old=set()
for k in ['dev','v4','v5','nominal']:
 old.update(p[k])
 for i in p[k]:check(i,k!='nominal')
for i in p['dev']:check(i,False)
for l in p['expert'].values():old.update(l)
extra=list(range(610000,610070));final=list(range(710000,710200))
for i in extra+final:assert i not in old;check(i)
p.update(expanded=p['dev']+extra,final=final)
f=Path('seeds/frozen.json');s=json.dumps(p)
if f.exists():assert f.read_text()==s
else:f.write_text(s);f.chmod(0o444)
Path('tests/freeze.ok').write_text(sha(f));print('unique starts',len(seen),sha(f))
