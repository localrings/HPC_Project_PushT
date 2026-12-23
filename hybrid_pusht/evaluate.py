import csv,json,time,argparse,itertools
from pathlib import Path
import numpy as np
import torch
from .online import Controller,PushTEnv,features,rollout
from .core import Policy, Episodes, SHA
from .offline import offline
from .visual import curves,posterior,intervene,video

@torch.inference_mode()
def benchmark(net,stats,steps=1000):
    dev=net.init.device
    def sync():
        if dev.type=='cuda':torch.cuda.synchronize()
    def measure(call,n):
        for _ in range(100):call()
        sync()
        times=[]
        for _ in range(steps):
            t=time.perf_counter();call();sync()
            times.append((time.perf_counter()-t)*1000)
        return dict(p50=float(np.median(times)),p95=float(np.percentile(times,95)),throughput=n*1000/float(np.mean(times)))
    result=dict(device=str(dev),GPU=torch.cuda.get_device_name() if dev.type=='cuda' else None,torch=torch.__version__,precision='fp32',compiled=False,steps=steps,warmup=100)
    for n in [1,16,64,256]:
        ctrl=Controller(net,stats,n)
        inp=torch.full((n,6),200.,device=dev)
        ctrl.step(inp,True)
        x=torch.zeros(n,2,device=dev);tau=torch.zeros(n,device=dev);v=torch.ones(n,dtype=torch.bool,device=dev)
        h=ctrl.h
        e=net.emb(torch.zeros(n,dtype=torch.long,device=dev)) if net.cond else None
        z=result[str(n)]={}
        z['backbone_ms']=measure(lambda:net.advance(h,inp,x,v),n)
        z['velocity_ms']=measure(lambda:net.velocity(x,tau,h,e),n)
        z['policy_ms']=measure(lambda:ctrl.step(inp),n)
        envs=[PushTEnv(legacy=True) for _ in range(n)]
        obs=[]
        for i,env in enumerate(envs):env.seed(200000+i%30);obs.append(env.reset())
        ctrl=Controller(net,stats,n)
        ctrl.step(torch.tensor(features(np.stack(obs)),device=dev),True)
        def env_step():
            sent=ctrl.step(torch.tensor(features(np.stack(obs)),device=dev),None)[0].cpu().numpy()
            done=[]
            for i,env in enumerate(envs):
                state,_,success,_=env.step(sent[i].astype(float))
                if success:done.append(i);state=env.reset()
                obs[i]=state
            if done:ctrl.reset_rows(done)
        z['end_to_end_ms']=measure(env_step,n)
    return result

def summary(rows):
    return {key:float(np.mean(v)) if (v:=[r[key] for r in rows.values() if r[key] is not None]) else None for key in next(iter(rows.values()))}

def diversity(net,stats,seeds,repeats):
    result={}
    for mode in ['argmax','categorical','persistent']:
        trials=[rollout(net,stats,seeds,mode,net.c['seed']+i) for i in range(repeats)]
        agg=summary({(i,s):r for i,(rs,_) in enumerate(trials) for s,r in rs.items()})
        dist=[];edge=[];direction=[]
        for a,b in itertools.combinations(trials,2):
            for s in seeds:
                x,y=a[1][s],b[1][s]
                n=min(len(x['action']),len(y['action']))
                edge.append(np.mean(x['edge'][:n]!=y['edge'][:n]))
                k=min(5,n-1)
                u,v=[z['action'][k]-z['action'][0] for z in (x,y)]
                direction.append(np.linalg.norm(u-v))
                if a[0][s]['success'] and b[0][s]['success']:
                    tracks=[z['action'][np.linspace(0,len(z['action'])-1,101).astype(int)] for z in (x,y)]
                    dist.append(np.linalg.norm(tracks[0]-tracks[1],axis=1).mean())
        agg.update(success_pairs=len(dist),success_distance=float(np.mean(dist)) if dist else None,edge_disagreement=float(np.mean(edge)),first5_difference=float(np.mean(direction)))
        result[mode]=agg
    return result

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--split',choices=['dev','test'],default='dev')
    p.add_argument('--decode',choices=['argmax','categorical','persistent'],default='argmax')
    p.add_argument('--benchmark',action='store_true');p.add_argument('--save-video',action='store_true')
    p.add_argument('--save-traces',action='store_true');p.add_argument('--repeats',type=int,default=0)
    p.add_argument('--device',default='cuda');p.add_argument('--out',type=Path)
    args=p.parse_args();torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    assert ck['sha']==SHA
    c=ck['config'];net=Policy(c).to(args.device);net.load_state_dict(ck['model']);net.eval()
    root=args.checkpoint.parent;out=args.out or (root/(args.split+'_'+args.decode))
    out.mkdir(parents=True,exist_ok=False)
    ds=Episodes(c,args.device)
    assert ck['stats']==ds.stats
    def write(k,d):
        (out/(k+'.json')).write_text(json.dumps(d,indent=2,allow_nan=False))
    if (root/'train.jsonl').exists():curves(root)
    for split in ['train','val' if args.split=='dev' else 'test']:
        target=out/(split+'.npz')
        write(split,offline(net,ds,split,target))
        if c['loss']['strategy']=='marginalize':posterior(target,out/(split+'_posterior.png'))
    lo,hi=c['eval'][args.split];seeds=list(range(lo,hi+1))
    calls=[0,0]
    def hook(i):
        def count(m,x,y):calls[i]+=len(y)
        return count
    hooks=[m.register_forward_hook(hook(i)) for i,m in enumerate([net.contact,net.head])]
    rows,traces=rollout(net,ds.stats,seeds,args.decode,seed=c['seed'])
    for handle in hooks:handle.remove()
    steps=sum(r['steps'] for r in rows.values());assert calls==[steps,steps-len(rows)]
    z=summary(rows);success=[r['steps'] for r in rows.values() if r['success']]
    z.update(epoch=ck['state']['epoch'],checkpoint=str(args.checkpoint),decode=args.decode,backbone=calls[0],nfe=calls[1],median_completion=float(np.median(success)) if success else None)
    with (out/'rollouts.csv').open('w') as file:
        w=csv.DictWriter(file,['seed',*rows[lo].keys()]);w.writeheader()
        for s in seeds:w.writerow(dict(seed=s,**rows[s]))
    if args.save_traces:
        for s in seeds:np.savez_compressed(out/f'trace_{s}.npz',**traces[s])
    if net.cond:z.update(intervene(net,ds.stats,traces,out/'intervention.png'))
    write('summary',z);print(z,flush=True)
    if args.save_video:
        for s in set([lo,max(seeds,key=lambda i:rows[i]['max_reward'])]):
            video(traces[s],out/f'rollout_{s}.mp4',c['name'],bool(c['loss']['edge_weight']))
    if args.repeats>1 and net.cond:write('diversity',diversity(net,ds.stats,seeds,args.repeats))
    if args.benchmark:write('benchmark',benchmark(net,ds.stats))
if __name__=='__main__':main()
