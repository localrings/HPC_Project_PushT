from pathlib import Path
import json
def build():
 tasks={}
 def add(name,d='D1',s=42,o='state6',prior=1,long=False):
  k=f'{name}_{d}_{s}'+('' if o=='state6' else '_'+o)
  reuse=Path('../PushT_V5_Overnight/runs',k,'DONE').exists()
  source=k if long else 'reuse' if reuse else 'train'
  if long:k+='_2U'
  tasks.setdefault(k,dict(priority=prior,cmd=['fit.py',k,name,d,str(s),'200' if long else '100',o,source],vision=o.startswith('cnn'),dataset=d))
  return k
 def done(k):return Path('runs',k,'DONE').exists()
 def rank(k):
  a=json.load(open(Path('runs',k,'selection.json')))['joint']
  return (a['success'],a['score'])
 names=['I-MR2','J-CF','MR2-CF','I-MR2-CF']
 core=[add(m,prior=0) for m in names]
 visual=[add('H-R',o=o,prior=0) for o in ['cnn4','cnn16','state8']]
 for m in ['J-R','MR2-R','I-R','H-R','S-R','F-R','B0-R','B-R','JP-R']:add(m)
 if Path('tests/pose.ok').exists():add('H-R',o='cnn16_pose',prior=0)
 best=cnn=None
 if all(map(done,core)):
  best=max(core,key=rank).split('_')[0]
  add(best,o='state8',prior=0)
  cf=max(core[1:],key=rank).split('_')[0]
  match={'J-CF':'J-R','MR2-CF':'MR2-R','I-MR2-CF':'I-MR2'}[cf]
  for s in [43,44]:
   for m in [best,match,cf]:add(m,s=s)
  for d in ['D2-N','D2-PR']:add(best,d)
  if done(match+'_D1_42') and rank(cf+'_D1_42')>rank(match+'_D1_42'):add(cf+':NULL')
  if Path('tests/vision5_cuda.ok').exists():
   for o in ('R2','O1','R1','H1','H2'):
    k=add('H-R',o=o,prior=-1 if o!='H2' else -.5)
    tasks[k]['vision']=o!='O1'
   eligible=['cnn4','cnn16','cnn16_pose','R1','R2','H1','H2']
   if all(done('H-R_D1_42_'+o) for o in eligible):
    cnn=max(eligible,key=lambda o:rank('H-R_D1_42_'+o))
    k=add('I-MR2',o=cnn,prior=-1.5);tasks[k]['vision']=True
 for m in ['I-R','S-R','H-R','J-R']:
  for s in [42,43,44]:add(m,{'H-R':'D2-N','J-R':'D2-PR'}.get(m,'D1'),s)
 for d in ['D2-N','D2-PR']:add('MR2-R',d)
 for m in ['Soft-Grad','Mix-Detach','U-Latent','MR2-P']:add(m)
 add('H-R','D2-PR')
 if cnn and all(map(done,tasks)):
  add(best,long=True,prior=2);
  pr=max([k for k in tasks if '_D2-PR_' in k and 'cnn' not in k and k.endswith('_42')],key=rank)
  add(pr.split('_')[0],'D2-PR',long=True,prior=2)
  add('MR2-R',long=True,prior=2)
 for k,v in list(tasks.items()):
  if not done(k):continue
  for kind,out in [('latency','latency.csv'),('test','test.csv'),('mechanism','MECH_DONE')]:
   obs=v['cmd'][6]
   if obs in ('R1','O1','R2','H1','H2') and kind=='mechanism':continue
   if kind=='mechanism' and (v['cmd'][4]!='42' or v['cmd'][3]!='D1' or v['cmd'][2] not in ['S-R','H-R','J-R','MR2-R','I-MR2','MR2-CF','J-CF','I-MR2-CF','U-Latent',best]):continue
   tasks[k+'@'+kind]=dict(priority=v['priority']-.1 if kind!='mechanism' else 1.5,cmd=['evaluate6.py',k,kind],vision=v['vision'],dataset=v['dataset'],out=str(Path('runs',k,out)))
 return tasks,dict(best=best,cnn=cnn)
