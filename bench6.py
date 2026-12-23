import multiprocessing as mp,os,time,json,sys,subprocess
from pathlib import Path
def worker(rank,vision,bar,q):
 from engine import setup,config,train_epoch,torch,copy
 ds,m,o=setup(config('H-R',obs='cnn16') if vision else config('I-MR2-CF'))
 ema=copy.deepcopy(m).requires_grad_(False)
 def batch():return train_epoch(m,ds,o,1,True,ema)
 batch();torch.cuda.synchronize()
 for n in range(1,(4 if vision else 5)+1):
  bar.wait()
  if rank<n:
   torch.cuda.reset_peak_memory_stats();start=time.perf_counter();cpu=time.process_time()
   a=[batch() for i in range(5)]
   torch.cuda.synchronize()
   q.put(dict(rank=rank,seconds=time.perf_counter()-start,cpu=time.process_time()-cpu,wait=sum(x['data_wait'] for x in a),peak=torch.cuda.max_memory_allocated()/2**20))
  bar.wait()
if __name__=='__main__':
 mode=sys.argv[1];v=mode=='vision';ctx=mp.get_context('spawn');N=4 if v else 5
 bar=ctx.Barrier(N+1,timeout=300);q=ctx.Queue()
 ps=[ctx.Process(target=worker,args=(i,v,bar,q)) for i in range(N)]
 for p in ps:p.start()
 a=[]
 for n in range(1,N+1):
  bar.wait();bar.wait();r=[q.get(timeout=60) for i in range(n)]
  sec=max(t['seconds'] for t in r)
  a.append(dict(n=n,updates_s=10*n/sec,step_ms=100*sec,load=os.getloadavg(),processes=r))
  print(a[-1],flush=True)
 for p in ps:p.join();assert p.exitcode==0
 best=max(t['updates_s'] for t in a)
 choice=min(t['n'] for t in a if t['updates_s']>=.95*best)
 Path('tests/bench_'+mode+'.json').write_text(json.dumps(dict(gpu=os.environ['CUDA_VISIBLE_DEVICES'],choice=choice,rows=a)))
