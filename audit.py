from frozen.env import PushTEnv,pymunk_to_shapely
import numpy as np, json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
def init(seed,l):
 e=PushTEnv(legacy=l);e.seed(int(seed));s=e.reset();return e,s
def stat(e):
 g=pymunk_to_shapely(e._get_goal_pose_body(e.goal_pose),e.block.shapes)
 return [*e._get_obs(),*e.agent.velocity,*e.block.velocity,e.block.angular_velocity,e._get_info()['n_contacts'],g.intersection(pymunk_to_shapely(e.block,e.block.shapes)).area/g.area]
def pair(seed):
 a,_=init(seed,True);b,_=init(seed,False)
 # reproduce pre-step placement of legacy=True using angle-first assignment
 r=np.random.RandomState(seed);x,y,u,v=r.randint(50,450),r.randint(50,450),r.randint(100,400),r.randint(100,400);angle=r.randn()*2*np.pi-np.pi
 p=np.array([x,y,u+45*np.sin(angle),v+45*(1-np.cos(angle)),angle])
 c=PushTEnv(legacy=False,reset_to_state=p);c.seed(seed);c.reset()
 z=dict(seed=seed,legacy=stat(a),modern=stat(b),restored=stat(c))
 errors=[]
 for i in range(40):
  act=np.clip(np.array([x,y])+i/40*(np.array([u,v])-[x,y]),0,512)
  a.step(act);c.step(act);errors.append(max(abs(np.subtract(stat(a),stat(c)))))
 z['error']=max(errors);return z
def replay(seed):
 z=dict(np.load('dataset/%d.npz'%seed));e,s=init(seed,False)
 err=np.max(np.abs(z['state'][0]-s));cov=0.
 for i,a in enumerate(z['action']):
  s,r,done,info=e.step(a);err=max(err,np.max(np.abs(s-z['next_state'][i])));cov=max(cov,abs(info['coverage']-z['coverage'][i]))
 return [int(seed),float(err),float(cov),bool(done)]
if __name__=='__main__':
 d=dict(np.load('data/mixed.npz'));v=dict(np.load('data/processed/pusht_clean_v1.npz'))
 ix=v['timestep']==0
 splits={k:v['seed'][ix&(v['split_id']==i)].astype(int).tolist() for i,k in enumerate(['train','val','test'])}
 pools=dict(dev=list(range(200000,200030)),v4=list(range(100000,100100)),v5=list(range(310000,310200)),nominal=list(range(400000,402500)),expert=splits)
 rows=list(d['observation'][d['timestep']==0].astype(float))
 def key(o):return tuple(np.round(o,3))
 seen=set(map(key,rows));assert len(seen)==len(rows)
 for k in ['dev','v4','v5','nominal']:
  for seed in pools[k]:
   _,s=init(seed,k!='nominal');u=key([*s[:4],np.cos(s[4]),np.sin(s[4])])
   assert u not in seen,(seed,u);seen.add(u)
 for seed in pools['dev']:
  _,s=init(seed,False);u=key([*s[:4],np.cos(s[4]),np.sin(s[4])]);assert u not in seen;seen.add(u)
 Path('seeds/pools.json').write_text(json.dumps(pools))
 print('isolated',len(seen),flush=True)
 with ProcessPoolExecutor(5) as ex:
  res=list(ex.map(pair,pools['dev']));Path('p0/physics.json').write_text(json.dumps(res))
  print('restore max',max(q['error'] for q in res),flush=True)
  r=list(ex.map(replay,splits['val']));Path('p0/replay.json').write_text(json.dumps(r));print('replay',len(r),np.max(r,0),np.min(r,0))

