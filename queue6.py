from plan import *
import os,time,sys,subprocess,fcntl,traceback,shutil
lock=open('queue.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def read(p):return json.load(open(p))
def gpu(g,kind,fields):
 return subprocess.check_output(['nvidia-smi','-i',str(g),'--query-'+kind+'='+fields,'--format=csv,noheader,nounits'],text=True).strip()
def owns(pid):
 try:return Path('/proc',str(pid),'cwd').resolve()==Path.cwd() and bool(Path('/proc',str(pid),'cmdline').read_bytes())
 except OSError:return False
state=read('status.json')['jobs'] if Path('status.json').exists() else {}
live={};quiet={}
def tick():
 jobs,choice=build();cfg=read('devices.json');gpus=cfg['devices']
 for typ in ['state','vision']:
  jobs['bench_'+typ]=dict(priority=-3 if typ=='state' else -2,cmd=['bench6.py',typ],vision=typ=='vision',dataset='D1',out='tests/bench_'+typ+'.json')
 for k,j in jobs.items():
  v=state.setdefault(k,dict(status='pending',attempt=0))
  v.update(j)
  if k=='S-R_D1_42' and v['status']=='failed' and v['attempt']==2 and Path('tests/s_reuse.ok').exists():
   v.update(status='retrying',retry_at=0)
  file=Path(j.get('out','runs/'+k+'/DONE'))
  if v['status']=='running':
   p=live.get(k)
   if (p and p.poll() is None) or (not p and owns(v['pid'])):
    v['stale']=time.time()-Path(v['log']).stat().st_mtime>1800
    continue
   live.pop(k,None)
   if not file.exists():
    log=Path(v['log']).read_text()[-3000:]
    v['error']=log[-450:];v['status']='retrying' if v['attempt']<2 and not any(s in log for s in ['AssertionError','non-finite','NaN','ValueError']) else 'failed'
    v['retry_at']=time.time()+120
  if file.is_file():v['status']='completed'
 stats={}
 for g in gpus:
  ids=set(map(int,gpu(g,'compute-apps','pid').split()))
  mem,util=map(int,gpu(g,'gpu','memory.free,utilization.gpu').split(','))
  busy=[k for k,v in state.items() if v['status']=='running' and v['gpu']==g]
  ext=ids-{state[k]['pid'] for k in busy}
  quiet[g]=quiet.get(g,0)+1 if util<8 else 0
  stats[g]=dict(external=sorted(ext),free=mem,util=util,active=busy)
  if any(k.startswith('bench_') or k.endswith('@latency') for k in busy):continue
  shared=bool(ext)
  if shared and (str(g) not in cfg['share'] or busy or quiet[g]<cfg['share'][str(g)]):continue
  if mem<18000 or shutil.disk_usage('.').free<40*2**30:continue
  latency=g==cfg['latency'] and any(k.endswith('@latency') and a['status']=='pending' for k,a in state.items())
  if latency and busy:
   if any(k=='H-R_D1_42_cnn4' for k in busy) and not Path('runs/H-R_D1_42_cnn4/checkpoints/raw85.pt').is_file():latency=False
   else:continue
  for k,v in sorted(state.items(),key=lambda t:t[1]['priority']):
   if latency and not k.endswith('@latency'):continue
   fresh=v['cmd'][0]=='fit.py' and v['cmd'][6] in ('R1','R2','O1','H1','H2')
   if g==cfg['latency'] and v['vision'] and v['cmd'][0]=='fit.py' and busy and not fresh:continue
   if fresh and v['cmd'][6]=='H2' and any(not Path('runs/H-R_D1_42_'+o+'/training.csv').is_file() for o in ('O1','R1','R2','H1')):continue
   if v['status'] not in ('pending','retrying','blocked') or time.time()<v.get('retry_at',0):continue
   mode='vision' if v['vision'] else 'state'
   if not Path('tests/cuda_'+mode+'.ok').exists() or (v['vision'] and not Path('data/vision',v['dataset']+'_128','accepted.json').exists()) or not Path(v['cmd'][0]).exists():
    v['status']='blocked';continue
   if k.startswith('bench_') or k.endswith('@latency'):
    if busy or shared:continue
    if k.endswith('@latency') and g!=cfg['latency']:continue
   bench=Path('tests/bench_'+mode+'.json')
   cap=1 if shared or not bench.exists() else read(bench)['choice']
   if not shared and all(Path('tests/bench_'+z+'.json').exists() for z in ['state','vision']):
    load=sum(.06 if state[b]['cmd'][-1]=='reuse' else 1/(3 if state[b]['vision'] else 5) for b in busy)
    extra=fresh and not shared and mem>52000 and len(busy)<5 and not any(b.endswith(('_R1','_R2','_H1','_H2','_O1')) for b in busy)
    if len(busy)>=5 or load+1/cap>(1.3501 if extra else 1.0001):continue
   elif len(busy)>=cap:continue
   if not k.startswith('bench_') and not bench.exists() and not shared:continue
   if not v['vision'] and v['priority']>0 and any(q['vision'] and q['priority']==0 and q['status']=='pending' for q in state.values()) and len(busy)>=2:continue
   v['attempt']+=1;log='logs/'+k+'.'+str(v['attempt'])
   with open(log,'a') as f:
    p=subprocess.Popen([sys.executable,'-u',*v['cmd']],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),stdout=f,stderr=subprocess.STDOUT)
   v.update(status='running',pid=p.pid,gpu=g,start=time.time(),log=log);live[k]=p
   print(time.ctime(),k,g,p.pid,flush=True);break
 tmp=Path('status.tmp');tmp.write_text(json.dumps(dict(time=time.time(),resources=stats,selection=choice,jobs=state),indent=2));tmp.replace('status.json')
while True:
 try:tick()
 except Exception:traceback.print_exc()
 time.sleep(12)
