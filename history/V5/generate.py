import numpy as np,json,sys,time,traceback,os,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from expert_v3 import Expert,run,PushTEnv
from src.geometry import geometry
pools=json.loads(Path('seeds/pools.json').read_text())
def stable(z):
 d=geometry(z['state']);a=d['contact_distance'];x,y=np.sort(a,axis=1)[:,:2].T
 c=np.where((np.r_[0,z['contacts'][:-1]]>0)&(x<=.25)&(x>=-1)&(y>.25)&(y-x>.25)&~d['inside']&(d['block_wall_gap']>1),a.argmin(1)+1,0)
 s=c[:-2][(c[:-2]==c[1:-1])&(c[1:-1]==c[2:])&(c[:-2]>0)]
 return s[np.r_[True,s[:-1]!=s[1:]]].tolist() if len(s) else []
def init(seed):
 e=PushTEnv(legacy=False);e.seed(seed);return e,e.reset()
def recover(seed,planner,base,pr):
 e,o=init(seed);rng=np.random.default_rng(planner)
 if pr:
  pre=dict(np.load(f'pool/prefix/{seed}.npz'));actions=pre['actions'];start=0;end=len(actions)
 else:
  n=len(base['action']);dur=int(rng.integers(1,4))
  k=np.arange(n);kind=seed%3
  candidates=k[(k>=6)&(k<n-dur-6)&[base['contacts']==0,base['contacts']>0,base['coverage']>.65][kind]]
  if not len(candidates):return None
  start=int(rng.choice(candidates));end=start+dur;actions=base['action'][:end].copy()
  angle=rng.uniform(0,2*np.pi);actions[start:]=np.clip(actions[start:]+rng.uniform(.5,1)*8.127023*np.array([np.cos(angle),np.sin(angle)]),0,512)
 rows=[]
 def step(a,edge,ok):
  nonlocal o
  s,r,done,i=e.step(a.astype(float));rows.append((o,a,s,r,i['n_contacts'],done,edge,ok));o=s
  return done
 for i,a in enumerate(actions):
  if step(a,base['planned_edge'][i] if i<start else -1,i<start):return None
 if pr:assert np.max(abs(o-pre['after']))<1e-6
 expert=Expert(planner);done=False
 while len(rows)<300 and not done:
  peak=rows[-1][3]*.95
  acts,intent=expert.plan(e)
  for j,a in enumerate(acts):
   done=step(np.asarray(a),intent[0],True)
   if done or len(rows)>=300:break
   if j>=4 and len(rows)<150 and rows[-1][4] and peak-rows[-1][3]*.95>.20 and peak>.45:break
   peak=max(peak,rows[-1][3]*.95)
 z=dict(zip('state action next_state reward contacts done planned_edge valid'.split(),map(np.asarray,zip(*rows))))
 z.update(start=start,end=end,original=actions if pr else base['action'][start:end],post=o)
 return z
def attempt(job):
 typ,seed,trial=job
 planner=seed+1000000*trial
 record=dict(type=typ,seed=seed,trial=trial,planner=planner,ok=False)
 try:
  base=None if typ=='N' else dict(np.load(f'dataset/{seed}.npz'))
  z=run(seed,False,trial)[2] if typ in ['N','M'] else recover(seed,planner,base,typ=='PR')
  if z is None:return record|dict(reason='overlap/early terminal/no eligible perturbation')
  record.update(steps=len(z['state']),success=bool(z['done'][-1]))
  if not record['success']:return record|dict(reason='timeout')
  n=len(z['state']);valid=z.get('valid',np.ones(n,bool));z['valid']=valid
  assert n<=300 and np.all((z['action']>=0)&(z['action']<=512)) and np.all((z['planned_edge'][valid]>=1)&(z['planned_edge'][valid]<=8))
  if base is not None:assert np.allclose(base['state'][0],z['state'][0],atol=1e-8,rtol=0)
  seq=stable(z);record.update(sequence=seq,first=seq[0] if seq else None,valid=int(valid.sum()),jerk=float(np.linalg.norm(np.diff(z['action'],n=3,axis=0),axis=1).mean()))
  if typ=='M':
   old=stable(base);sample=lambda q:q['state'][np.linspace(0,len(q['state'])-1,100).astype(int),:2]
   dist=np.linalg.norm(sample(z)-sample(base),axis=1).mean();record.update(original_sequence=old,distance=float(dist))
   if not old or not seq or dist<25 or (old[0]==seq[0] and (old==seq or dist<45)):return record|dict(reason='insufficient diversity')
  if typ in ['R','PR']:
   start,end=z['start'],z['end'];assert not valid[start:end].any() and valid[end:].all()
   record.update(start=start,end=end,post_steps=n-end,restart_reward=float(z['reward'][end-1]))
   if n-end<5:return record|dict(reason='short recovery')
   if typ=='R':record.update(offset=float(np.linalg.norm(z['action'][start:end]-z['original'],axis=1).mean()),state_shift=float(np.linalg.norm(z['state'][end,:4]-base['state'][end,:4])))
  e,s=init(seed);err=0.;cov=[]
  from env import pymunk_to_shapely
  goal=pymunk_to_shapely(e._get_goal_pose_body(e.goal_pose),e.block.shapes)
  for i,a in enumerate(z['action']):
   s,r,done,info=e.step(a.astype(float));err=max(err,float(np.max(abs(s-z['next_state'][i]))))
   cov.append(goal.intersection(pymunk_to_shapely(e.block,e.block.shapes)).area/goal.area)
   assert done==z['done'][i] and info['n_contacts']==z['contacts'][i]
  assert err<1e-5 and cov[-1]>.95
  if 'coverage' in z:assert np.max(abs(z['coverage']-cov))<1e-6
  z.update(coverage=np.array(cov),seed=seed,planner=planner)
  p=Path(f'pool/{typ}/{seed}_{trial}.npz');np.savez_compressed(p,**z)
  return record|dict(ok=True,path=str(p),error=err,coverage=cov[-1],sha=hashlib.sha256(p.read_bytes()).hexdigest())
 except Exception:return record|dict(reason='error',error=traceback.format_exc())
def build(typ,pilot):
 root=Path('pool')/typ;root.mkdir(exist_ok=True);log=root/'audit.jsonl'
 hist=[json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
 ids=pools['nominal'] if typ=='N' else pools['expert']['train']
 if typ=='PR':ids=[s for s in ids if Path(f'pool/prefix/{s}.npz').exists()]
 target=6 if pilot else dict(N=800,M=400,R=400,PR=200)[typ]
 need=0 if pilot else dict(N=129000,M=32250,R=32250,PR=32250)[typ]
 accepted={x['seed'] for x in hist if x['ok']};seen={(x['seed'],x['trial']) for x in hist}
 total=sum(x['valid'] for x in hist if x['ok'])
 workers=4 if typ=='N' else 2
 with ProcessPoolExecutor(workers) as ex,log.open('a') as f:
  for trial in ([0,1,2] if typ=='N' else [20,21,22,23]):
   for i in range(0,len(ids),workers):
    if len(accepted)>=target and total>=need:break
    jobs=[(typ,s,trial) for s in ids[i:i+workers] if s not in accepted and (s,trial) not in seen]
    for x in ex.map(attempt,jobs):
     print(json.dumps(x),file=f,flush=True)
     if x['ok']:accepted.add(x['seed']);total+=x['valid']
     if x.get('reason')=='error':raise RuntimeError(x['error'])
 print(typ,len(accepted),total)
 if len(accepted)<(6 if pilot else dict(N=800,M=200,R=200,PR=100)[typ]):raise RuntimeError('insufficient accepted trajectories')
 (root/('pilot' if pilot else 'done')).write_text(json.dumps([len(accepted),total]))
if __name__=='__main__':build(sys.argv[1],len(sys.argv)>2)

