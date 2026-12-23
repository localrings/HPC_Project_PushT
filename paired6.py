import csv,numpy as np,collections,json
from pathlib import Path
def paired():
 data={};pairs=[];contact=[]
 for f in Path('runs').glob('*/test.csv'):
  a=list(csv.DictReader(open(f)));k=f.parent.name
  assert len(a) in [1600,200]
  scenes=collections.defaultdict(list)
  for x in a:scenes[int(x['scene'])].append([float(x['success']),float(x['score'])])
  assert sorted(scenes)==list(range(710000,710200))
  data[k]=np.array([scenes[i] for i in sorted(scenes)]).mean(1)
  track=np.load(f.parent/'final_rows.npz')['tracks']
  from src.geometry import geometry
  match=total=0;hist=np.zeros((8,8),int)
  for path in track:
   end=np.flatnonzero(path[:,-1]);n=end[0]+1 if len(end) else len(path)
   obs=path[1:n,:5];d=geometry(obs);u=d['contact_distance'];b,c=np.sort(u)[:,:2].T
   ok=(path[1:n,8]>0)&(b>=-1)&(b<=.25)&(c>.25)&~d['inside']&(d['block_wall_gap']>1)
   p=path[:n-1,7].astype(int)[ok];r=u.argmin(1)[ok]
   np.add.at(hist,(p,r),1);match+=int((p==r).sum());total+=len(r)
  if not k.startswith(('B0-','B-R')):
   q=hist.sum(1)/max(1,total);H=-sum(x*np.log(x) for x in q if x>0)
   contact.append(dict(model=k,rep=0,eligible=total,geometry_match=match/max(1,total) if 'Latent' not in k else '',mode_entropy=H,effective_modes=np.exp(H),matrix=json.dumps(hist.tolist())))
 rng=np.random.default_rng(42);ids=rng.integers(0,200,(5000,200))
 for k,x in data.items():
  for base in ['J-R_D1_42','I-R_D1_42','H-R_D1_42','MR2-R_D1_42','S-R_D1_42','I-MR2_D1_42','F-R_D1_42',k.split('_cnn')[0]+'_state8']:
   if k==base or base not in data:continue
   d=x-data[base];lo,hi=np.percentile(d[ids].mean(1),[2.5,97.5],axis=0)
   for i,m in enumerate(['success','score']):pairs.append(dict(model=k,ref=base,metric=m,diff=d.mean(0)[i],low=lo[i],high=hi[i]))
 for name,a in [('paired_bootstrap',pairs),('contact_geometry',contact)]:
  if a:
   f=Path('results',name+'.csv');tmp=f.with_suffix('.tmp')
   with tmp.open('w') as h:
    w=csv.DictWriter(h,a[0].keys());w.writeheader();w.writerows(a)
   tmp.replace(f)
if __name__=='__main__':paired()
