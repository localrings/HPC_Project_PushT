from sim import *
import sys
root=Path('pool/prefix');root.mkdir(exist_ok=True)
pilot=len(sys.argv)>1
net,stats,_,ep=loadold('J');assert ep==80
for i in range(0,32 if pilot else 800,32):
 seeds=pools['expert']['train'][i:i+32]
 if (root/f'block{i}').exists():continue
 with torch.inference_mode():
  ctrl=Controller(net,stats,len(seeds),'categorical')
  env=[];obs=[]
  for s in seeds:
   e=PushTEnv(legacy=False);e.seed(s);obs.append(e.reset());env.append(e)
  gum=torch.tensor(np.stack([noise(s,303,150) for s in seeds],1),device='cuda')
  a=[[] for _ in seeds];c=[[] for _ in seeds];done=set();log=[]
  for t in range(150):
   if len(done)==len(seeds):break
   ctrl.noise=lambda n:gum[t]
   acts=ctrl.step(torch.tensor(features(np.array(obs)),device='cuda'),t==0)[0].cpu().numpy().astype(float)
   time.sleep(.012)
   for j,s in enumerate(seeds):
    if j in done:continue
    obs[j],r,hit,info=env[j].step(acts[j]);a[j].append(acts[j]);c[j].append(info['coverage'])
    if info['n_contacts']:last=t
    if not t:env[j].last_touch=-1
    if info['n_contacts']:env[j].last_touch=t
    reason=None
    if hit:reason='success'
    elif t>=20 and max(c[j])-c[j][-1]>.18:reason='drop'
    elif t-env[j].last_touch>=45:reason='no_contact'
    elif t>=55 and np.ptp(c[j][-40:])<.025:reason='plateau'
    elif t>=30 and np.max(np.ptp(a[j][-24:],axis=0))<8:reason='repeat'
    if reason or t==149:
     done.add(j);log.append(dict(seed=s,rep=303,t=t,reason=reason or 'no_trigger'))
     if reason and not hit:np.savez(root/f'{s}.npz',actions=np.array(a[j]),after=obs[j],reason=reason)
  (root/f'block{i}').write_text(json.dumps(log));print(i,len(list(root.glob('*.npz'))),flush=True)

