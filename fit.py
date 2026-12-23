from engine import *
import fcntl,shutil,platform
V5=Path('../PushT_V5_Overnight/runs')
def save(p,obj):
 q=p.with_suffix('.tmp');torch.save(obj,q);q.replace(p)
def dump(p,o):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(o,indent=2));q.replace(p)
def evaluate(net,stats,seeds,path,mode='main',trace=False):
 rows=[];samples=[]
 for i in range(8 if net.cond and mode=='main' else 1):
  for j in range(0,len(seeds),100):
   a,b=run(net,stats,seeds[j:j+100],offset=i,keep=trace,mode=mode)
   rows+=a
   if trace and i==0:samples.append(b)
  print(path,i,summary(rows),flush=True)
 savecsv(path,rows)
 if trace:np.savez_compressed(path.with_suffix('.npz'),tracks=np.concatenate(samples))
 return summary(rows)|{'old30':summary([x for x in rows if x['scene'] in pools['dev']]) if seeds==pools['expanded'] else None}
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def link(a,b):
 t=b.with_suffix('.partial');t.unlink(missing_ok=True);os.link(a,t);t.replace(b)
def select(p,dev):
 score=max(dev,key=lambda r:r['score']);success=max(dev,key=lambda r:r['success'])
 joint=max([r for r in dev if r['score']>=score['score']-.01],key=lambda r:(r['success'],r['score']))
 for label,r in [('score',score),('success',success),('joint',joint)]:
  link(p/'checkpoints'/(r['key']+'.pt'),p/('best_'+label+'.pt'))
 dump(p/'selection.json',dict(joint=joint,score=score,success=success))
def main(key,name,d,seed,epochs,obs,source):
 seed=int(seed);epochs=int(epochs)
 p=Path('runs',key);p.mkdir(exist_ok=True)
 lock=open(p/'job.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (p/'DONE').exists():return
 cp=p/'checkpoints';cp.mkdir(exist_ok=True)
 c=config(name,seed,d,epochs,obs)
 assert Path('tests/freeze.ok').read_text()==hashlib.sha256(Path('seeds/frozen.json').read_bytes()).hexdigest()
 assert (not c['tokens'] or (visionpath(c)/'accepted.json').exists())
 policy=Path('eval_interval.json')
 fast=policy.exists() and key in json.load(open(policy))['keys']
 if (p/'config.yaml').exists():
  oldcfg=yaml.safe_load((p/'config.yaml').read_text())
  if fast:
   assert oldcfg['eval']['every'] in (5,20)
   oldcfg['eval']['every']=5
  assert oldcfg==c
 if fast:
  c['eval']['every']=20
  print('checkpoint interval 5, dev interval 20',flush=True)
 (p/'config.yaml').write_text(yaml.safe_dump(c))
 (p/'command.txt').write_text('CUDA_VISIBLE_DEVICES='+os.getenv('CUDA_VISIBLE_DEVICES')+' python -u '+' '.join(sys.argv))
 ds,net,opt=setup(c);ema=copy.deepcopy(net).requires_grad_(False)
 hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path('.').glob('*.py')}
 dump(p/'metadata.json',dict(code=hashes,commit=None,gpu=os.environ['CUDA_VISIBLE_DEVICES'],device=torch.cuda.get_device_name(),torch=torch.__version__,parameters=sum(a.numel() for a in net.parameters()),data=c['sha'],seed=seed,source=source))
 train=[];dev=[];base=p/'last.pt'
 if source=='reuse':
  assert not c['cf'] and obs=='state6'
 elif base.exists() or epochs==200:
  where=p if base.exists() else Path('runs',source)
  ck=load(where/'last.pt');train,dev=ck['train'],ck['dev']
  if where!=p:
   if 'opt' not in ck:
    old=load(V5/source/'last.pt')
    assert old['epoch']==100 and old['config']['sha']==c['sha'] and old['config']['name']==name
    ck.update({a:old[a] for a in ['model','opt','cuda','cpu']})
    train=[json.load(open(V5/source/f'epoch{i}.json')) for i in range(1,101)]
    ck['ema']=ck['model']
    (p/'ema_start.txt').write_text('EMA initialized from V5 raw checkpoint at epoch 100. No EMA weights exist for epochs 1-100.')
   assert len(train)==100 and ck['config']['name']==name and ck['config']['dataset']==d
   for f in (where/'checkpoints').glob('*.pt'):link(f,cp/f.name)
  net.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['opt'])
  torch.set_rng_state(ck['cpu']);torch.cuda.set_rng_state(ck['cuda'])
  if fast:print('restored model, EMA, optimizer and RNG at epoch',len(train),flush=True)
 for ep in range(5 if source=='reuse' else len(train)+1,epochs+1,5 if source=='reuse' else 1):
  if source!='reuse':
   row=train_epoch(net,ds,opt,ep,ema=ema);train.append(row)
   assert math.isfinite(row['loss'])
   savecsv(p/'training.csv',[{k:v for k,v in a.items() if type(v) not in (list,dict)} for a in train])
   print('epoch',ep,'seconds',row['seconds'],flush=True)
  if ep%5==0:
   for tag,model in [('raw',net)]+([] if source=='reuse' else [('ema',ema)]):
    k=tag+str(ep);f=cp/(k+'.pt')
    if source=='reuse':
     old=load(V5/key/f'ep{ep}.pt');model.load_state_dict(old['model']);assert old['config']['sha']==c['sha']
    save(f,dict(config=c,stats=ds.stats,epoch=ep,tag=tag,model=model.state_dict()))
    if fast and ep%20!=0:continue
    metrics=evaluate(model,ds.stats,pools['expanded'],p/(k+'.csv'))
    old30=metrics.pop('old30');dev.append(dict(key=k,epoch=ep,tag=tag,dev30_score=old30['score'],dev30_success=old30['success'],**metrics))
    savecsv(p/'development.csv',dev);select(p,[r for r in dev if r['epoch']%20==0] if fast else dev)
  if source!='reuse':
   save(base,dict(config=c,model=net.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),train=train,dev=dev,cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()))
  else:save(base,dict(config=c,model=net.state_dict(),dev=dev))
 (p/'DONE').touch()
if __name__=='__main__':main(*sys.argv[1:])
