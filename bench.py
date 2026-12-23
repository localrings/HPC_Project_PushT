import multiprocessing as mp,os,time,json,sys,subprocess
from pathlib import Path
def task(rank,count,bar,q):
 from train5 import setup,config,train_epoch,torch
 ds,net,opt=setup(config('J-R'));torch.cuda.reset_peak_memory_stats()
 for _ in range(2):train_epoch(net,ds,opt,1,True)
 torch.cuda.synchronize()
 for n in range(1,count+1):
  bar.wait()
  if rank<n:
   t=time.perf_counter()
   for _ in range(6):train_epoch(net,ds,opt,1,True)
   torch.cuda.synchronize();q.put((rank,time.perf_counter()-t,torch.cuda.max_memory_allocated()/2**20))
  bar.wait()
if __name__=='__main__':
 ctx=mp.get_context('spawn');count=5;bar=ctx.Barrier(count+1,timeout=160);q=ctx.Queue()
 procs=[ctx.Process(target=task,args=(i,count,bar,q)) for i in range(count)]
 for p in procs:p.start()
 rows=[]
 for n in range(1,count+1):
  bar.wait();bar.wait();r=[q.get() for _ in range(n)]
  seconds=max(x[1] for x in r)
  a=dict(n=n,seconds=seconds,updates_s=n*12/seconds,worst_ms=seconds*1000/12,peak_tensor_mb=sum(x[2] for x in r))
  print('BENCH',a,flush=True);rows.append(a)
 for p in procs:p.join();assert p.exitcode==0
 peak=max(a['updates_s'] for a in rows)
 choice=min(a['n'] for a in rows if a['updates_s']>=peak*.95)
 Path('tests/bench.json').write_text(json.dumps(dict(rows=rows,choice=choice)))

