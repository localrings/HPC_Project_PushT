"""Paired development summaries for all finished or running experiments."""
import csv,json,time,sys
from pathlib import Path
from itertools import combinations
import numpy as np

def compare():
    data={}
    for path in sorted(Path('runs').glob('*/42/rollout_metrics.csv')):
        runs={}
        for r in csv.DictReader(path.open()):
            if r.get('max_reward') and r.get('success'):
                runs.setdefault(int(r['epoch']),{})[int(r['seed'])]=[float(r[k]) for k in ('max_reward','success','delta','jerk','clip')]
        data[path.parents[1].name]={e:q for e,q in runs.items() if len(q)==30}
    temp=Path('runs/paired.tmp')
    with temp.open('w') as f:
        w=csv.writer(f)
        w.writerow('left right epoch n reward_diff reward_wins reward_losses success_diff delta_diff jerk_diff clipping_diff'.split())
        for left,right in combinations(data,2):
            a,b=data[left],data[right]
            for ep in sorted(a.keys()&b.keys()):
                seeds=sorted(a[ep].keys()&b[ep].keys())
                x=np.array([a[ep][s] for s in seeds])-np.array([b[ep][s] for s in seeds])
                diff=x.mean(0)
                w.writerow([left,right,ep,len(x),diff[0],(x[:,0]>0).sum(),(x[:,0]<0).sum(),*diff[1:]])
    temp.replace('runs/paired.csv')
if __name__=='__main__':
    while True:
        compare()
        if '--watch' not in sys.argv or not any(Path('/proc',p.read_text().strip()).exists() for p in Path('runs').glob('queue*.pid')):break
        time.sleep(60)
