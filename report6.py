from pathlib import Path
import json,html,csv,statistics as st,time,fcntl,traceback,datetime
def rows(f):
 if not f.exists():return []
 return list(csv.DictReader(open(f)))
def save(n,a):
 if a:
  f=Path('results',n+'.csv');t=f.with_suffix('.tmp')
  with open(t,'w') as o:
   w=csv.DictWriter(o,list(dict.fromkeys(k for x in a for k in x)));w.writeheader();w.writerows(a)
  t.replace(f)
def build():
 s=json.load(open('status.json'));jobs=s['jobs'];progress=[];perf=[];lat=[];mech=[];vision=[];multi=[]
 for k,v in jobs.items():
  if v['cmd'][0]!='fit.py':continue
  p=Path('runs',k);tr=rows(p/'training.csv');dev=rows(p/'development.csv')
  a=dict(model=k,status=v['status'],GPU=v.get('gpu',''),source=v['cmd'][-1],epoch=(tr or dev or [{}])[-1].get('epoch',''),dev_records=len(dev))
  if tr:a.update(seconds=round(float(tr[-1]['seconds']),2),actions=tr[-1]['actions'],updates_s=round(float(tr[-1]['updates'])/float(tr[-1]['seconds']),2))
  if (p/'selection.json').exists():
   r=json.load(open(p/'selection.json'))['joint'];a.update(joint=r['key'],dev_success=r['success'],dev_score=r['score'])
  progress.append(a)
  if (p/'test.csv').exists():
   for x in rows(p/'metrics.csv'):
    perf.append(x)
    if v['cmd'][6]!='state6':vision.append(x)
  lat+=rows(p/'latency.csv')
  mech.extend(rows(p/'mechanisms.csv'))
 for x in perf:
  key=x['model'].split('_')
  if key[2]!='42':continue
  ids=['_'.join(key[:2]+[str(i)]+key[3:]) for i in [42,43,44]]
  z=[r for r in perf if r['model'] in ids]
  if len(z)==3:
   m=dict(model=ids[0])
   for f in ['score','success']:
    vals=[float(r[f]) for r in z];m[f]=st.mean(vals);m[f+'_std']=st.stdev(vals)
   multi.append(m)
 stamp=str(datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))))[:19]
 title=f'PushT V6 · {stamp} 北京时间'
 summary=f'已完成独立测试 {len(perf)} 组。开发集覆盖 100 个场景，最终测试覆盖另外 200 个场景。每个随机策略按每场景 8 条轨迹取平均。未完成的实验暂不参与结论。'
 doc=['<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><style>body{font:15px/1.6 system-ui;background:#f5f7f9;color:#173649;margin:3%}div{overflow:auto}table{border-collapse:collapse;background:white;white-space:nowrap}td,th{padding:7px 12px;border-bottom:1px solid #dae2e7}th{background:#164458;color:white}tr:hover{background:#ddf3ef}</style>',f'<h1>{title}</h1><p>{summary}</p><p>点击表头排序。训练过程中的 joint 为暂选权重。复用任务只复评 V5 权重。</p>']
 for n,h,z in [('progress','训练与扩展开发集',progress),('architecture_ablation','最终测试',perf),('vision_comparison','视觉与本体对照',vision),('seed_comparison','三种子统计',multi),('latency_comparison','推理延迟（ms）',lat),('mechanism_analysis','机制干预',mech)]:
  save(n,z);doc.append('<h2>'+h+'</h2>')
  if not z:doc.append('待完成');continue
  keys=list(dict.fromkeys(k for r in z for k in r));doc.append('<div><table><thead><tr>'+''.join('<th>'+k+'</th>' for k in keys)+'</tr></thead><tbody>')
  for r in z:doc.append('<tr>'+''.join('<td>'+html.escape(str(r.get(k,'')))+'</td>' for k in keys)+'</tr>')
  doc.append('</tbody></table></div>')
 doc.append("""<script>document.querySelectorAll('th').forEach(h=>h.onclick=()=>{let b=h.closest('table').tBodies[0],f=r=>r.cells[h.cellIndex].innerText;h.asc=!h.asc;b.append(...Array.from(b.rows).sort((x,y)=>(h.asc?1:-1)*(isNaN(+f(x))?f(x).localeCompare(f(y)):f(x)-f(y))))})</script>""")
 for n,c in [('V6_report.html',''.join(doc)),('V6_summary.md','# '+title+'\n\n'+summary)]:
  p=Path('reports',n);t=p.with_suffix('.tmp');t.write_text(c);t.replace(p)
if __name__=='__main__':
 lock=open('report.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  try:build()
  except Exception:traceback.print_exc()
  time.sleep(90)
