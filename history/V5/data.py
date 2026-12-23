import numpy as np,json,hashlib,sys
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(name):
 path=Path('data')/(name+'.npz');meta=path.with_suffix('.json')
 if meta.exists():
  assert sha(path)==json.loads(meta.read_text())['sha'];return
 z=dict(np.load('data/mixed.npz'));assert sha('data/mixed.npz')==json.loads(Path('dataset_audit/audit.json').read_text())['mixed_sha256']
 z['delta_loss_mask']|=z['timestep']==0
 z['joint_loss_mask']=z['delta_loss_mask']&z['edge_loss_mask']
 stats=json.loads(z['stats_json'].item())
 v=dict(np.load('data/processed/pusht_clean_v1.npz'))
 ep=v['seed'][v['timestep']==0];z['group']=np.r_[ep,-np.arange(1,207)][z['episode_id']]
 assert len(ep)==1000
 quotas={'N':[128986,0,0,0],'M':[96740,32246,0,0],'R':[96740,0,32246,0],'MR':[64494,32246,32246,0],'PR':[96740,0,0,32246]}.get(name[3:],[0]*4)
 srcs=[];parts=[];info={};eid=len(z['episode_ends'])
 for sid,(typ,q) in enumerate(zip(['N','M','R','PR'],quotas),2):
  if not q:continue
  root=Path('pool')/typ;assert (root/'done').exists()
  total=0
  for line in (root/'audit.jsonl').read_text().splitlines():
   r=json.loads(line)
   if not r['ok']:continue
   assert sha(r['path'])==r['sha']
   a=dict(np.load(r['path']));n=len(a['state']);valid=a['valid'];o=a['state']
   assert r['seed'] in (json.loads(Path('seeds/pools.json').read_text())['nominal'] if typ=='N' else ep[v['split_id'][v['timestep']==0]==0])
   if typ in ('R','PR'):
    assert not valid[int(a['start']):int(a['end'])].any() and valid[int(a['end']):].all()
   edges=np.where(valid,a['planned_edge']-1,-100)
   assert np.all((edges[valid]>=0)&(edges[valid]<8))
   parts.append(dict(source=np.full(n,sid),episode_id=np.full(n,eid),timestep=np.arange(n),split_id=np.zeros(n,int),action=a['action'],observation=np.c_[o[:,:4],np.cos(o[:,4]),np.sin(o[:,4])],edge_class=edges,edge_loss_mask=valid,delta_loss_mask=valid,joint_loss_mask=valid,lookahead_steps=np.zeros(n),leaving_edge=np.zeros(n),contact_class=np.zeros(n),group=np.full(n,r['seed'])))
   eid+=1;total+=int(valid.sum());srcs.append(r['path'])
   if total>=q:break
  info[typ]=dict(target=q,available=total)
  if total<q:raise ValueError(info)
 if parts:
  for k in parts[0]:z[k]=np.concatenate([z[k]]+[a[k].astype(z[k].dtype) for a in parts])
  z['episode_ends']=np.cumsum(np.bincount(z['episode_id']))
 for k in ['action','observation']:
  r=stats['obs' if k=='observation' else k];x=(z[k]-r['mean'])/r['std'];assert np.isfinite(x).all()
  info[k]={str(i):float(abs(x[z['source']==i]).max()) for i in np.unique(z['source'])}
 assert len(set(z['episode_id']))==eid
 np.savez(path,**z);meta.write_text(json.dumps(dict(sha=sha(path),sources=srcs,data=info,stats=stats,quotas=quotas),indent=2))
if __name__=='__main__':build(sys.argv[1])

