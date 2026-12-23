from engine import *
from loss6 import grid_joint
import traceback
assert hashlib.sha256(Path('seeds/frozen.json').read_bytes()).hexdigest()==Path('tests/freeze.ok').read_text()
torch.manual_seed(42)
device=sys.argv[1] if len(sys.argv)>1 else 'cpu'
vision=len(sys.argv)>2
for name,obs in ([('H-R','cnn4'),('H-R','cnn16'),('I-MR2-CF','cnn16'),('B0-R','cnn4')] if vision else [(x,'state6') for x in ['I-MR2','J-CF','MR2-CF','I-MR2-CF','J-CF:NULL','Soft-Grad','Mix-Detach','U-Latent']]+[('H-R','state8')]):
 c=config(name,obs=obs)
 ds,m,opt=setup(c,device);b=ds.batch(np.arange(2),40);assert b['t'].size(1)==40
 encode(m,ds,b)
 assert b['z'].shape==(2,40,c['tokens']+1,256)
 h=m.reset(2);pc=torch.full((2,),-1,device=device)
 with torch.no_grad():
  t=b['t'][:,0];x=b['prev'][:,0];z=b['z'][:,0]
  a=m.advance(h,z,x,t>0,t,pc)[0];hh=h.clone();hh[:,0]+=torch.randn_like(hh[:,0]);y=m.advance(hh,z,x,t>0,t,pc)[0]
  if c['arch']=='J':
   assert torch.allclose(a[:,1],y[:,1],atol=1e-6)
   assert m.block[1,0] and m.block[2:,:2].all() and not m.block[0].any() and not m.block[1:,2:].any()
  if c['rate']==2:assert torch.equal(m.advance(h,z,x,t==0,t+1,pc)[0][:,0],h[:,0])
  b['me'][:]=True;b['edge'][:]=torch.arange(40,device=device)%8
  b['me'][:,30]=False;b['edge'][:,30]=-100
  torch.manual_seed(123);u=unroll(m,b,h,pc)
  if m.cf:
   assert (b['pc'][:,0]==-1).all() and (b['pc'][:,31]>=0).all() and (b['pc'][:,32]==7).all()
   b['edge'][:,4]=0;torch.manual_seed(123);v=unroll(m,b,h,pc)
   assert torch.equal(u[1][:,:5],v[1][:,:5])
   assert torch.equal(u[1][:,5],v[1][:,5])==c['null']
   b['edge'][:,4]=4
  torch.manual_seed(123);w=[];state=h;last=pc
  for start,end in [(0,32),(32,40)]:
   sub={k:v[:,start:end] for k,v in b.items()};state,q,l,last=unroll(m,sub,state,last);w.append(q)
  assert torch.allclose(torch.cat(w,1),u[1],atol=1e-6)
  if c['obs']=='state6' and not c['cf']:
   base=Base(c).to(device);base.load_state_dict(m.state_dict())
   ref=base.advance(h,b['obs'][:,0],x,t>0,t)[0]
   same=m.advance(h,m.obs(b['obs'][:,0]),x,t>0,t,pc)[0]
   print('per-step vs V5 max',float((ref-same).abs().max()),'batched vs V5 max',float((a-ref).abs().max()))
   assert torch.equal(same,ref) and torch.allclose(a,ref,atol=1e-5,rtol=1e-5)
 row=train_epoch(m,ds,opt,1,True,copy.deepcopy(m));assert np.isfinite(row['loss'])
 result,_=run(m,ds.stats,pools['dev'][:2],limit=8)
 print(name,obs,device,row['loss'],result[0]['score'],flush=True)
 del ds,m,opt
l=torch.randn(7,8,requires_grad=True);v=torch.randn(7,8,2);u=torch.randn(7,2)
j=grid_joint(l,v,u,1);(-j.logsumexp(1).sum()).backward()
assert torch.allclose(l.grad,l.softmax(1)-j.softmax(1),atol=1e-6)
for name in ['F-R','Soft-Grad','Mix-Detach','H-R']:
 m=Policy(config(name));l=torch.randn(2,1,8,requires_grad=True)
 b=dict(ma=torch.ones(2,1,dtype=torch.bool),me=torch.zeros(2,1,dtype=torch.bool),real=torch.ones(2,1,dtype=torch.bool),t=torch.zeros(2,1,dtype=torch.long),edge=torch.full((2,1),-100),prev=torch.randn(2,1,2),y=torch.randn(2,1,2))
 z=objective(m,b,m.reset(2)[:,None],l)[0];z.backward()
 assert (l.grad.abs().sum().item()>0)==(name in ['Soft-Grad','H-R'])
print('passed',device,vision);Path('tests/'+device+('_vision' if vision else '_state')+'.ok').touch()
