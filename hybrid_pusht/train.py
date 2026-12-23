import argparse,csv,json,os,random,time,sys,subprocess
from pathlib import Path
import numpy as np
import torch,yaml
from .core import Policy, Episodes, config, SHA, metrics, objective, unroll,hashlib
from .online import rollout
from .offline import offline

def log(path,row):
    with path.open('a') as f:print(json.dumps(row,allow_nan=False),file=f,flush=True)
def save(path,ck):
    tmp=path.with_suffix('.tmp')
    torch.save(ck,tmp);os.replace(tmp,path)
def restore(path,net,opt):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert ck['sha']==SHA and ck['config']==net.c
    net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
    torch.set_rng_state(ck['rng']);random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng'])
    if ck['cuda'] is not None:torch.cuda.set_rng_state(ck['cuda'])
    return ck['state']

def epoch_train(net,ds,opt,ids,state,limit=None,check=False):
    net.train()
    c=net.c;cfg=c['train'];bs=cfg['batch'];L=cfg['tbptt'];dev=net.init.device
    assert L%c['flow']['H']==0
    gpu=dev.type=='cuda'
    if gpu:torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    start=time.perf_counter()
    detail=torch.zeros(5,device=dev) if net.cond and not c["loss"]["alpha"] else None
    tot=torch.zeros(5,device=dev);frames=0;before=state['step']
    for i in range(0,len(ids),bs):
        ix,counts=zip(*ids[i:i+bs])
        b=ds.batch(list(ix),limit)
        count=torch.tensor(counts,device=dev)[:,None]
        keep=(b['ma'].long().cumsum(1)<=count)
        for k in ['real','ma','me']:b[k]=b[k]&keep
        n,t=b['t'].shape;h=net.reset(n)
        frames+=int(b['real'].sum())
        for off in range(1,t,L):
            s=off if off>1 else 0
            end=min(t,off+L)
            block={k:x[:,s:end] for k,x in b.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=gpu and cfg['amp']=='bf16'):
                h,z,logits=unroll(net,b,h,s,end)
                loss,vec=objective(net,block,z,logits,detail)
            h=h.detach();tot+=vec
            if not (vec[3]+vec[4]*(c['loss']['edge_weight']>0)).item(): continue
            loss.backward()
            if check and s==0:
                for name,p in net.named_parameters():
                    if not c['loss']['edge_weight'] and name.startswith('contact'):continue
                    assert p.grad is not None and torch.isfinite(p.grad).all(),name
            torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['clip'],error_if_nonfinite=True)
            opt.step();state['step']+=1
            if state['step'] in (1,10) or state['step']%100==0:print('update',state['step'],float(loss.detach()),flush=True)
    if gpu:torch.cuda.synchronize()
    duration=time.perf_counter()-start
    a=metrics(c,tot)
    if detail is not None:
        known,missing,nk,nm,hits=detail.tolist()
        assert nk+nm==a['actions'] and a['flow']==0
        a.update(known_grid=known/max(nk,1),missing_grid=missing/max(nm,1),
                 known_n=int(nk),missing_n=int(nm),edge_accuracy=hits/max(a['edges'],1))
        if c['loss']['strategy']=='marginalize':a['marginal_nll']=a['missing_grid']
    a.update(frames=frames,seconds=duration,fps=frames/duration,valid_fps=a['actions']/duration,ms_per_update=1000*duration/(state['step']-before),peak_mb=torch.cuda.max_memory_allocated()/2**20 if gpu else 0)
    return a

def dev_eval(net,ds,epoch,out,seeds,limit=None):
    rows,traces=rollout(net,ds.stats,seeds,limit=limit)
    path=out/'rollout_metrics.csv'
    with path.open('a') as f:
        w=csv.DictWriter(f,['epoch','seed',*next(iter(rows.values())).keys()])
        if f.tell()==0:w.writeheader()
        for seed,row in rows.items(): w.writerow(dict(epoch=epoch,seed=seed,**row))
    succ=[r['steps'] for r in rows.values() if r['success']]
    agg=dict(epoch=epoch,success=len(succ)/len(rows),max_reward=float(np.mean([r['max_reward'] for r in rows.values()])),median_success_steps=float(np.median(succ)) if succ else None)
    log(out/'dev.jsonl',agg)
    for seed in seeds[:3]:np.savez_compressed(out/f'traces/{epoch:03}_{seed}.npz',**traces[seed])
    if net.cond and not net.c['loss']['alpha']:
        # Exact training-time comparison with standalone evaluation.
        np.savez_compressed(out/f'traces/compare_{epoch:03}.npz',
            **{f'{seed}_{k}':traces[seed][k] for seed in seeds for k in ('action','reward','edge','next_obs')})
    return agg

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--data');p.add_argument('--seed',type=int);p.add_argument('--device',default='cuda')
    args=p.parse_args();out=args.out;c=config(args.config)
    if args.seed is not None:c['seed']=args.seed
    if args.data:c['data']=args.data
    if args.smoke:c['smoke']=True
    out.mkdir(parents=True,exist_ok=args.resume)
    for k in ('plots','videos','traces'):(out/k).mkdir(exist_ok=True)
    dev=torch.device(args.device)
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(c['seed']);random.seed(c['seed']);np.random.seed(c['seed'])
    ds=Episodes(c,dev)
    net=Policy(c).to(dev)
    cfg=c['train']
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'],fused=dev.type=='cuda')
    version=hashlib.sha256(b''.join(x.read_bytes() for x in sorted(Path('hybrid_pusht').glob('*.py')))).hexdigest()
    counts={k:sum(p.numel() for p in v.parameters()) for k,v in net.named_children()}
    counts.update({k:v.numel() for k,v in net.named_parameters(recurse=False)})
    counts['total']=sum(p.numel() for p in net.parameters())
    counts['trainable']=sum(p.numel() for p in net.parameters() if p.requires_grad)
    meta=dict(python=sys.version,torch=torch.__version__,gpu=torch.cuda.get_device_name() if dev.type=='cuda' else 'cpu',cuda=torch.version.cuda,visible=os.getenv('CUDA_VISIBLE_DEVICES'),version=version,sha=SHA,command=sys.argv)
    print(meta,counts,flush=True)
    if not args.resume:
        (out/'config.yaml').write_text(yaml.safe_dump(c))
        (out/'model_summary.txt').write_text(json.dumps(counts,indent=2)+'\n'+str(net))
        (out/'environment.json').write_text(json.dumps(meta,indent=2))
    state=dict(epoch=0,step=0,best_val=float('inf'),best_dev=-1.)
    if args.resume:state=restore(out/'last.pt',net,opt)
    def checkpoint(name):
        save(out/(name+'.pt'),dict(model=net.state_dict(),optimizer=opt.state_dict(),config=c,state=state,stats=ds.stats,sha=SHA,version=version,rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if dev.type=='cuda' else None,python_rng=random.getstate(),numpy_rng=np.random.get_state()))
    torch.manual_seed(c['seed']+1) if not args.resume else None
    if args.smoke:
        first=epoch_train(net,ds,opt,ds.ids[0][:32],state,65,True)
        print('real batch',first,flush=True)
        assert state['step']==2
        checkpoint('smoke')
        z=net.init.detach().clone()
        expected=torch.rand(8,device=dev)
        with torch.no_grad():net.init.zero_()
        state=restore(out/'smoke.pt',net,opt)
        assert torch.equal(z,net.init) and torch.equal(expected,torch.rand(8,device=dev))
        ids=ds.ids[0][:4]
        for i in range(24):
            torch.manual_seed(c['seed'])
            a=epoch_train(net,ds,opt,ids,state)
            log(out/'fit.jsonl',a)
            if i==0:base=a
            if i%10==0:print(i,a,flush=True)
        print('final',a,flush=True)
        assert a['grid']<base['grid']*.8 and a['ce']<base['ce']*.8
        checkpoint('fitted')
        print(dev_eval(net,ds,0,out,[200000,200001,200002],limit=300),flush=True)
        print('SMOKE PASS',flush=True)
        return
    for epoch in range(state['epoch']+1,cfg['epochs']+1):
        start=time.perf_counter()
        ids=ds.sample(c['seed']+epoch)
        tr=epoch_train(net,ds,opt,ids,state)
        assert tr['actions']==160232;tr.update(v3=128186,human=32046,updates=state['step']-state.get('previous',0));state['previous']=state['step']
        state['epoch']=epoch
        print('train',epoch,tr,flush=True)
        if epoch%5:
            checkpoint('last');log(out/'train.jsonl',dict(epoch=epoch,step=state['step'],wall_seconds=time.perf_counter()-start,**tr));continue
        with torch.inference_mode():val=offline(net,ds)
        log(out/'validation.jsonl',dict(epoch=epoch,**val))
        score=val['groups']['all']['px']
        print('val',epoch,score,val['groups']['all'].get('acc'),flush=True)
        if score<state['best_val']:
            state['best_val']=score;checkpoint('best_val')
        if epoch%c['eval']['every']==0:
            lo,hi=c['eval']['dev']
            result=dev_eval(net,ds,epoch,out,list(range(lo,hi+1)))
            print('dev',result,flush=True)
            if result['success']>state.get('best_success',-1):
                state['best_success']=result['success'];checkpoint('best_success')
            if result['max_reward']>state['best_dev']:
                state['best_dev']=result['max_reward'];checkpoint('best_dev')
        checkpoint('last')
        log(out/'train.jsonl',dict(epoch=epoch,step=state['step'],wall_seconds=time.perf_counter()-start,**tr))
    print('DONE',state,flush=True)

if __name__=='__main__':main()
