from tview import *
from torch.nn import functional as F
import traceback,fcntl
out=Path('results/vision_diag');out.mkdir(exist_ok=True)
def enc(m,q,prop,stats,rgb=None):
 om,osd,*_=params(stats,'cpu')
 x=(torch.tensor(q)-om)/osd
 k=m.c['obs']
 if k=='state8':return m.obs(torch.cat([x,prop[:,2:]],1))
 if k=='O1':return m.obs((x[:,2:],prop))
 if rgb is None:rgb=np.stack([render(o) for o in q])
 return m.obs((torch.tensor(rgb),prop))
def relative(x):
 a,b=x.float().flatten(1).chunk(2)
 return ((a-b).norm(dim=1)/a.norm(dim=1).clamp_min(1e-8)).numpy()
@torch.no_grad()
def effect(m,s):
 n=len(A);om,osd,am,sd=params(s,'cpu');h=m.reset(n)
 g=torch.tensor(np.stack([noise(k,0) for k in seeds],1))
 records=[];buf=[]
 def hook(module,inp,y):buf.append(y.detach())
 handle=m.obs.cnn.register_forward_hook(hook) if hasattr(m.obs,'cnn') else None
 for j in range(64):
  r=A[:,j,:5];u=r.copy();dx=np.where(r[:,2]<256,128,-128);u[:,2]+=dx
  d=geometry(u);valid=(d['block_wall_gap']>=0)&(~d['inside'])&(d['contact_distance'].min(1)>0)
  vel=(r[:,:2]-A[:,max(j-1,0),:2])*10
  prop=scaleprop(torch.tensor(np.c_[r[:,:2],vel,np.full(n,j>0)],dtype=torch.float))
  prev=(torch.tensor(A[:,j-1,5:7] if j else r[:,:2],dtype=torch.float)-am)/sd
  buf.clear();z=enc(m,features(np.vstack([r,u])),prop.repeat(2,1),s)
  ht,l,e,y=decide(m,h.repeat(2,1,1),z,prev.repeat(2,1),torch.full((2*n,),j),g[j].repeat(2,1))
  h=ht[:n]
  act=(am+sd*y).clamp(0,512);a,b=act.chunk(2);p,q=l.softmax(-1).chunk(2)
  vals=dict(token_rel=relative(z if m.c['obs']=='state8' else z[:,:-1]),transformer_rel=relative(ht),edge_tv=(p-q).abs().sum(1).numpy()/2,edge_flip=(e[:n]!=e[n:]).float().numpy(),action_px=(a-b).norm(dim=1).numpy(),projected_px=(b-a)[:,0].numpy()*np.sign(dx))
  if buf:vals['cnn_rel']=relative(buf[0])
  for i in np.flatnonzero(valid):records.append(dict(scene=int(seeds[i]),t=j,**{k:float(v[i]) for k,v in vals.items()}))
 if handle:handle.remove()
 return records
def probe(m,s):
 z=np.load('data/D1.npz');rgb=np.load('data/vision/D1_128/rgb.npy',mmap_mode='r')
 ids=np.r_[np.flatnonzero(z['split_id']==0)[::64],np.flatnonzero(z['split_id']==1)[::32]]
 test=z['split_id'][ids]==1;o=z['observation'][ids].astype('f')
 y=torch.tensor(o[:,2:]);prop=scaleprop(torch.tensor(np.c_[o[:,:2],np.zeros((len(o),3),'f')]))
 chunks=[]
 with torch.no_grad():
  for i in range(0,len(o),32):
   a=slice(i,i+32);x=enc(m,o[a],prop[a],s,rgb[ids[a]])
   if m.c['obs']!='state8':x=x[:,:-1]
   if x.size(1)==64:x=F.avg_pool2d(x.transpose(1,2).reshape(-1,256,8,8),2)
   chunks.append(x.flatten(1))
 X=torch.cat(chunks);X=(X-X[~test].mean(0))/X[~test].std(0).clamp_min(.001)
 u=y[~test].mean(0);d=y[~test].std(0);b=(y[~test]-u)/d;w=X[~test];v=X[test];rows=[]
 for method in ['linear','MLP']:
  torch.manual_seed(42)
  if method=='linear':
   K=w@w.T;pred=(v@w.T)@torch.linalg.solve(K+torch.eye(len(w))*len(w)*.01,b)
  else:
   net=nn.Sequential(nn.Linear(w.size(1),64),nn.SiLU(),nn.Linear(64,4));opt=torch.optim.AdamW(net.parameters(),lr=.001)
   for ep in range(20):
    for a in torch.randperm(len(w)).split(128):
     opt.zero_grad();(net(w[a])-b[a]).square().mean().backward();opt.step()
   pred=net(v).detach()
  pred=pred*d+u;target=y[test]
  ang=torch.atan2(pred[:,3],pred[:,2])-torch.atan2(target[:,3],target[:,2])
  rows.append(dict(method=method,train=len(w),val=len(v),position_px=float((pred-target)[:,:2].norm(dim=1).mean()),angle_deg=float(torch.atan2(ang.sin(),ang.cos()).abs().mean()*180/np.pi)))
 return rows
def measure(k,tag):
 p=Path('runs',k,'checkpoints',tag+'.pt');dest=out/(k+'_'+tag+'.json')
 if dest.exists() or not p.exists():return
 ck=load(p);m=Policy(ck['config']).eval();m.load_state_dict(ck['model']);s=ck['stats']
 rows=effect(m,s);savecsv(out/(k+'_'+tag+'.csv'),rows)
 q=dict(model=k,tag=tag,D1=dict(n=len(rows),**{a:np.mean([r[a] for r in rows]) for a in rows[0] if a not in ['scene','t']}),D2=probe(m,s))
 dump(dest,q);print(q,flush=True)
def loop():
 lock=open(out/'lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  keys=['H-R_D1_42_'+v for v in ['state8','cnn16','cnn4','cnn16_pose','O1','R1','R2','H1','H2']]
  c=json.load(open('status.json'))['selection'].get('cnn')
  if c:keys.append('I-MR2_D1_42_'+c)
  for tag in ['ema40','ema10','ema100']:
   for k in keys:
    try:measure(k,tag)
    except Exception:traceback.print_exc()
  data=[json.load(open(p)) for p in sorted(out.glob('*.json'))]
  if data:
   savecsv('results/visual_D1.csv',[dict(model=q['model'],tag=q['tag'],**q['D1']) for q in data])
   savecsv('results/visual_D2.csv',[dict(model=q['model'],tag=q['tag'],**r) for q in data for r in q['D2']])
  if c and all((out/(k+'_ema100.json')).exists() for k in keys):break
  time.sleep(120)
if __name__=='__main__':loop()
