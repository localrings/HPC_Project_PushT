from fit import *
@torch.inference_mode()
def main():
 d=Path('reports/shared_speed');d.mkdir(exist_ok=True)
 env=PushTEnv(legacy=True);env.seed(200000);x=features(np.array([env.reset()]))
 rgb=render(x[0],128)[None].copy();pr=np.c_[x[:,:2],np.zeros((1,3),'f')]
 models={};logs=[]
 for k in ('state8','cnn16','R2'):
  ck=load(Path('runs/H-R_D1_42_'+k+'/checkpoints/ema10.pt'));m=Policy(ck['config']).cuda().eval();m.load_state_dict(ck['model'])
  om,sd,am,ad=params(ck['stats']);a=(torch.tensor(x[:,:2],device='cuda')-am)/ad
  models[k]=[m,om,sd,am,ad,a,m.reset(1),torch.zeros(1,dtype=torch.long,device='cuda'),torch.full((1,),-1,device='cuda',dtype=torch.long)]
 torch.cuda.synchronize()
 rng=np.random.default_rng(42)
 for i in range(1100):
  for k in rng.permutation(list(models)):
   m,om,sd,am,ad,a,h,t,pc=models[k]
   start=time.perf_counter()
   obs=torch.as_tensor(x if k=='state8' else rgb,device='cuda')
   pos=scaleprop(torch.as_tensor(pr,device='cuda'))
   inp=torch.cat(((obs-om)/sd,pos[:,2:]),1) if k=='state8' else (obs,pos)
   z=m.obs(inp)
   h,l,pc,y=decide(m,h,z,a,t,-torch.empty((1,8),device='cuda').exponential_().log(),pc=pc)
   action=(am+ad*y).clamp(0,512);a=(action-am)/ad;t+=1
   out=action.cpu().numpy();torch.cuda.synchronize()
   ms=(time.perf_counter()-start)*1000
   models[k][5:]=[a,h,t,pc]
   if i>=100:logs.append(dict(model=k,iteration=i-100,ms=ms))
  if i%250==0:print(i,flush=True)
 savecsv(d/'samples.csv',logs)
 for k in models:
  a=[v['ms'] for v in logs if v['model']==k]
  print(k,len(a),np.percentile(a,[50,95,99]),sum(p.numel() for p in models[k][0].parameters()))
main()
