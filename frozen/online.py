import numpy as np
import torch
from .env import PushTEnv
from src.geometry import geometry

class Controller:
    def __init__(self,net,stats,n,decode='argmax',seed=42):
        self.net=net; self.decode=decode
        self.dev=net.init.device
        self.rng=torch.Generator(device=self.dev).manual_seed(seed)
        self.f=net.c['flow']; self.temp=net.c['eval']['temperature']
        def params(key):return [torch.tensor(stats[key][k],device=self.dev) for k in ('mean','std')]
        self.om,self.os=params('obs'); self.am,self.std=params('action')
        self.h=net.reset(n).clone()
        self.read=self.h.clone()
        self.t=torch.zeros(n,dtype=torch.long,device=self.dev)
        self.prev=torch.zeros(n,2,device=self.dev)
        self.gum=self.noise(n)
    def noise(self,n):
        return -torch.empty(n,self.net.c['model']['classes'],device=self.dev).exponential_(generator=self.rng).log()
    def reset_rows(self,ids):
        self.h[ids]=self.net.reset(len(ids))
        self.read[ids]=self.h[ids]
        self.gum[ids]=self.noise(len(ids))
        self.t[ids]=0;self.prev[ids]=0
    def retain(self,ids):
        for key in ['h','read','gum','t','prev']:
            setattr(self,key,getattr(self,key)[ids])
    def step(self,o,bootstrap=False):
        # Synchronous batches avoid index synchronization. Mixed resets use bootstrap=None.
        net=self.net; f=self.f; H=f['H']
        valid=self.t>0
        self.h,logits=net.advance(self.h,(o-self.om)/self.os,self.prev,valid)
        if self.decode=='argmax':edge=logits.argmax(-1)
        elif self.decode=='persistent':edge=(logits/self.temp+self.gum).argmax(-1)
        elif self.decode=='categorical':edge=(logits/self.temp+self.noise(len(o))).argmax(-1)
        else:raise ValueError(self.decode)
        j=(self.t-1)%H
        if f['rd']==f['rm']==1:self.read=self.h
        else:
            for i,r in enumerate((f['rd'],f['rm'])):
                self.read[:,i]=torch.where((j%r==0)[:,None],self.h[:,i],self.read[:,i])
        cmd=o[:,:2].clone()
        mixed=bootstrap is None
        if mixed: bootstrap=not bool(valid.any())
        if not bootstrap:
            ix=valid if mixed else slice(None)
            tau=(j.float()/H if f['phase'] else torch.zeros_like(j).float())
            e=net.emb(edge[ix]) if net.cond else None
            v=net.velocity(self.prev[ix],tau[ix],self.read[ix],e)
            cmd[ix]=self.am+self.std*(self.prev[ix]+v.float()/H)
        sent=cmd.clamp(0,512)
        self.prev=(sent-self.am)/self.std
        self.t=self.t+1
        return sent,edge,logits.softmax(-1),(cmd!=sent).any(-1)

def features(states):
    return np.column_stack([states[:,:4],np.cos(states[:,4]),np.sin(states[:,4])]).astype('f4')

def summarize(z,success,lags):
    a=z['action'];t=len(a);r=z['reward']
    diff=lambda k:float(np.linalg.norm(np.diff(a,n=k,axis=0),axis=1).mean()) if t>k else None
    geom=geometry(z['obs'])
    hit=(geom['contact_distance'].min(1)<=.25)&(z['n_contacts']>0)&~geom['inside']
    sw=int(np.count_nonzero(np.diff(z['edge'])))
    p=z['prob']
    row=dict(max_coverage=float(z['coverage'].max()),final_coverage=float(z['coverage'][-1]),success=int(success),max_reward=float(r.max()),final_reward=float(r[-1]),steps=t,clip=float(z['clip'].mean()),delta=diff(1),acceleration=diff(2),jerk=diff(3),
             contact_loss=float((hit[:-1]&~hit[1:]).sum()/max(1,hit[:-1].sum())),switches=sw,switch_rate=sw/max(1,t-1),segment=t/(sw+1),entropy=float(-(p*np.log(p.clip(1e-12))).sum(1).mean()))
    for name,x in zip(('d','m'),z['memory'].transpose(1,0,2)):
        x=x-x.mean(0);row[name+'_var']=float((x*x).mean())
        for k in lags:
            u,v=x[k:],x[:-k]
            den=np.linalg.norm(u)*np.linalg.norm(v)
            row[name+str(k)]=float((u*v).sum()/den) if den>1e-9 else None
    wrap=z['phase'][1:]==0
    mag=np.linalg.norm(np.diff(a,axis=0),axis=1)
    for key,mask in [('wrap',wrap),('other',~wrap)]:
        row[key+'_delta']=float(mag[mask].mean()) if mask.any() else None
    return row

@torch.inference_mode()
def rollout(net,stats,seeds,decode='argmax',seed=42,limit=None):
    net.eval()
    envs=[]; obs=[];active=list(range(len(seeds))); logs=[[] for _ in seeds]
    for s in seeds:
        e=PushTEnv(legacy=True);e.seed(int(s));obs.append(e.reset());envs.append(e)
    ctrl=Controller(net,stats,len(seeds),decode,seed)
    cfg=net.c['eval']; result={}; traces={}
    for t in range(limit or cfg['max_steps']):
        if not active:break
        raw=np.array(obs)
        inp=torch.tensor(features(raw),device=net.init.device)
        a,edge,p,clip=ctrl.step(inp,bootstrap=t==0)
        v=torch.cat((a,edge[:,None],p,clip[:,None],ctrl.h.flatten(1)),1).float().cpu().numpy()
        assert np.isfinite(v).all()
        new=[];keep=[];obs=[]
        for i,b in enumerate(active):
            e=envs[b];n=e._get_info()['n_contacts']
            state,reward,done,info=e.step(v[i,:2].astype(float))
            logs[b].append(dict(obs=raw[i],action=v[i,:2],edge=int(v[i,2]),prob=v[i,3:11],clip=bool(v[i,11]),memory=v[i,12:].reshape(2,-1),reward=reward,coverage=info['coverage'],n_contacts=n,phase=-1 if t==0 else (t-1)%net.c['flow']['H'],next_obs=state))
            if done or t+1==(limit or cfg['max_steps']):
                z={k:np.array([row[k] for row in logs[b]]) for k in logs[b][0]}
                traces[seeds[b]]=z
                result[seeds[b]]=summarize(z,done,cfg['lags'])
                if not net.c['loss']['edge_weight']:
                    for k in ['switches','switch_rate','segment','entropy']:result[seeds[b]][k]=None
            else:
                new.append(b);obs.append(state);keep.append(i)
        if new and len(new)<len(active):ctrl.retain(keep)
        active=new
    return result,traces
