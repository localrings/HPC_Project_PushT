from pathlib import Path
import numpy as np,torch,csv,json,sys
from network import LightweightCNNEncoder
torch.set_num_threads(1)
root=Path('data/vision/D1_128');z=np.load('data/D1.npz');rgb=np.load(root/'rgb.npy',mmap_mode='r')
ids=np.r_[np.flatnonzero(z['split_id']==0)[::32],np.flatnonzero(z['split_id']==1)[::16]]
test=z['split_id'][ids]==1;o=z['observation'][ids].astype(float)
y=np.c_[o[:,2:4],o[:,4:],o[:,2:4]-o[:,:2]]
rows=[]
for tokens in (4,16):
 p=Path('runs/H-R_D1_42_cnn'+str(tokens))
 for model in ('random','raw10','ema10'):
  torch.manual_seed(42);net=LightweightCNNEncoder(tokens).eval()
  if model!='random':
   ck=torch.load(p/'checkpoints'/(model+'.pt'),map_location='cpu',weights_only=False)
   net.load_state_dict({k[4:]:v for k,v in ck['model'].items() if k.startswith('obs.')})
  a=[]
  with torch.inference_mode():
   for i in range(0,len(ids),64):
    x=torch.from_numpy(rgb[ids[i:i+64]]).permute(0,3,1,2).float()/255
    a.append(net.cnn(x).flatten(1).numpy())
  X=np.concatenate(a).astype(float);u=X[~test].mean(0);s=X[~test].std(0);X=(X-u)/np.maximum(s,.001)
  A=X[~test];b=y[~test].mean(0);w=np.linalg.solve(A.T@A+len(A)*.01*np.eye(A.shape[1]),A.T@(y[~test]-b))
  pred=X[test]@w+b;err=pred-y[test]
  angle=np.arctan2(pred[:,3],pred[:,2])-np.arctan2(y[test,3],y[test,2])
  row=dict(tokens=tokens,model=model,frames=len(err),position_px=np.linalg.norm(err[:,:2],axis=1).mean(),orientation_deg=np.abs(np.angle(np.exp(1j*angle))).mean()*180/np.pi,relative_px=np.linalg.norm(err[:,4:],axis=1).mean())
  rows.append(row);print(row,flush=True)
with open('results/pose_probe10.csv','w') as f:
 w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
