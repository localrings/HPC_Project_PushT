from fit import *
from network import Base
with torch.no_grad():
 ck=load(V5/'S-R_D1_42/ep5.pt')
 m=Policy(config('S-R')).eval();old=Base(ck['config']).eval()
 for v in [m,old]:v.load_state_dict(ck['model'],strict=True)
 h=m.reset(4);x=torch.randn(4,6);y=torch.randn(4,2);t=torch.arange(4)
 a=m.advance(h,m.obs(x),y,t>0,t);b=old.advance(h,x,y,t>0,t)
 assert all(torch.equal(j,k) for j,k in zip(a,b))
 Path('tests/s_reuse.ok').touch();print('S exact')
ds,m,opt=setup(config('H-R',obs='cnn16_pose'),'cpu')
r=train_epoch(m,ds,opt,1,True);assert np.isfinite(r['loss']) and m.pose_head[-1].weight.grad.abs().sum()>0
Path('tests/pose.ok').touch();print('pose ok')
