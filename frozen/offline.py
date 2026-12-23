import torch
from .core import phase,unroll,objective,metrics,mixture

def avg(x):return x.float().mean().item() if x.numel() else None

def measure(data,sel,edge_enabled):
    err,oracle,pred,gt,ma,me=[data[k] for k in ['err','oracle','pred','edge','ma','me']]
    v=sel&ma
    e=sel&me
    j=v&me
    right=pred==gt
    out=dict(n=int(v.sum()),px=avg(err[v]),mse_px2=avg(err[v]**2))
    if edge_enabled:
        mat=torch.bincount(8*gt[e]+pred[e],minlength=64).reshape(8,8)
        f1=2*mat.diag()/(mat.sum(0)+mat.sum(1)).clamp_min(1)
        out.update(edge_n=int(e.sum()),acc=avg(right[e]),macro_f1=avg(f1) if e.any() else None,
            supports=mat.sum(1).tolist(),oracle=avg(oracle[j]),pred_joint=avg(err[j]),gap=avg((err-oracle)[j]),
            correct_px=avg(err[j&right]),wrong_px=avg(err[j&~right]),joint10=avg(right[j]&(err[j]<10)))
    return out

@torch.no_grad()
def offline(net,ds,split='val',out=None):
    net.eval()
    c=net.c;f=c['flow'];dev=net.init.device
    ids=ds.ids[['train','val','test'].index(split)]
    allrows=[];tot=torch.zeros(5,device=dev)
    with torch.random.fork_rng(devices=[dev.index or 0] if dev.type=='cuda' else []):
        torch.manual_seed(c['seed'])
        for chunk in range(0,len(ids),32):
            b=ds.batch(ids[chunk:chunk+32])
            _,h,logit=unroll(net,b,net.reset(len(b['t'])),0,b['t'].shape[1])
            _,z=objective(net,b,h,logit)
            tot+=z
            real=b['real']
            d={k:b[k][real] for k in ('source','t','me','ma','edge','lead','leaving','free')}
            x,y,h,l=[w[real] for w in (b['prev'],b['y'],h,logit)]
            d['pred']=l.argmax(-1)
            tau=phase(d['t'],f)
            def error(e):
                v=net.velocity(x,tau,h,e)
                return torch.linalg.norm((x+v/f['H']-y)*ds.scale,dim=1)
            d['err']=error(net.emb(d['pred']) if net.cond else None)
            d['oracle']=error(net.emb(d['edge'].clamp_min(0))) if net.cond else d['err']
            if net.cond:
                p=l.softmax(-1)
                v=net.modes(x,tau,h)
                d['dmode']=(p*((v-(v*p[...,None]).sum(1,keepdim=True))**2).sum(-1)).sum(1)
                d['p']=p
                d['distance']=torch.cdist(v,v).sum((1,2))/56
                u=f['H']*(y-x)
                d['r']=mixture(l,v,v,u,u,c['loss']['sigma_velocity'])[2]
            allrows.append({k:t.cpu() for k,t in d.items()})
    a={k:torch.cat([z[k] for z in allrows]) for k in allrows[0]}
    goal=a['me'];t=a['t'];lead=a['lead'];j=(t-1)%f['H']
    groups={'human':a['source']==1,'v3':a['source']==0,'all':t>=0,'current':goal&(lead==0),'soon':goal&(lead>=1)&(lead<=3),'approach':goal&(lead>=4)&(lead<=10),'early':goal&(lead>=11)&(lead<=30),'missing':~goal,'free':a['free'],'leaving':a['leaving'],'wrap':(j==0)&(t>1)}
    ret=metrics(c,tot)
    ret['groups']={k:measure(a,v,c['loss']['edge_weight']) for k,v in groups.items()}
    ret['phase']=[dict(n=int(((j==i)&a['ma']).sum()),px=avg(a['err'][(j==i)&a['ma']])) for i in range(f['H'])]
    if net.cond:
        z=~goal&a['ma'];p=a['p'][z];r=a['r'][z]
        log=lambda x:x.clamp_min(1e-20).log()
        ret['diagnostics']=dict(prior_entropy=avg(-(p*log(p)).sum(1)),posterior_entropy=avg(-(r*log(r)).sum(1)),max_r=avg(r.max(1).values),
            kl_r_p=avg((r*(log(r)-log(p))).sum(1)),prior=p.mean(0).tolist(),posterior=r.mean(0).tolist(),mode_dist=avg(a['distance'][z]),dmode=avg(a['dmode'][a['ma']]),usage=torch.bincount(a['pred'],minlength=8).tolist())
        if out is not None:
            import numpy as np
            np.savez_compressed(out,**{k:v.numpy() for k,v in a.items()})
    return ret
