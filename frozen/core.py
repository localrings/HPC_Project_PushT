import json, hashlib
from pathlib import Path
import numpy as np
import yaml
import torch
from torch import nn
from torch.nn import functional as F

SHA=json.loads(Path('dataset_audit/audit.json').read_text())['mixed_sha256']
def config(name):
    path=Path(name) if str(name).endswith('.yaml') else Path('configs/v3')/(name+'.yaml')
    c=yaml.safe_load(path.with_name('base.yaml').read_text())
    for k,v in yaml.safe_load(path.read_text()).items():
        if isinstance(v,dict): c[k].update(v)
        else: c[k]=v
    c['name']=path.stem
    assert all(c['flow']['H']%c['flow'][k]==0 for k in ('rd','rm'))
    return c

class Episodes:
    def __init__(self,c,device):
        path=Path(c['data'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
        d=dict(np.load(path,allow_pickle=False))
        self.stats=json.loads(d['stats_json'].item())
        self.ids=[np.unique(d['episode_id'][d['split_id']==i]) for i in range(3)]
        self.length=np.diff(np.r_[0,d['episode_ends']])
        assert np.array_equal(d['timestep']==0,np.r_[True,np.diff(d['episode_id'])!=0])
        assert np.array_equal(d['joint_loss_mask'],d['edge_loss_mask']&d['delta_loss_mask'])
        assert np.all(d['edge_class'][~d['edge_loss_mask']]==-100)
        def norm(key,x):
            s=self.stats[key]
            return (x-np.float32(s['mean']))/np.float32(s['std'])
        y=norm('action',d['action'])
        prev=np.roll(y,1,0)
        prev[d['timestep']==0]=0
        self.scale=torch.tensor(self.stats['action']['std'],device=device)
        a=dict(source=d['source'],obs=norm('obs',d['observation']),prev=prev,y=y,edge=d['edge_class'].astype('i8'),
            ma=d['delta_loss_mask'],me=d['edge_loss_mask'],t=d['timestep'],real=np.ones(len(y),bool),
            lead=d['lookahead_steps'],leaving=d['leaving_edge'],free=d['contact_class']==0)
        self.buf={}
        for key,x in a.items():
            z=np.zeros((len(self.length),self.length.max(),*x.shape[1:]),dtype=x.dtype)
            z[d['episode_id'],d['timestep']]=x
            self.buf[key]=torch.tensor(z,device=device)
        self.source=d['source'][d['timestep']==0]
        self.nact=np.bincount(d['episode_id'],weights=d['delta_loss_mask']).astype(int)
    def sample(self,seed):
        rng=np.random.default_rng(seed)
        ids=self.ids[0]
        v=ids[self.source[ids]==0];human=ids[self.source[ids]==1]
        rows=[(i,self.nact[i]) for i in v]
        left=32046
        while left:
            for i in rng.permutation(human):
                count=min(left,self.nact[i]);rows.append((i,count));left-=count
                if not left:break
        rng.shuffle(rows)
        rows.sort(key=lambda r:self.length[r[0]]//48)
        batches=[rows[i:i+32] for i in range(0,len(rows),32)]
        rng.shuffle(batches[:-1]) # shuffle full batches below
        return [r for j in rng.permutation(len(batches)-1) for r in batches[j]]+batches[-1]
    def batch(self,ids,limit=None):
        n=min(self.length[ids].max(),limit or 100000)
        ix=torch.as_tensor(ids,device=self.scale.device)
        return {k:x.index_select(0,ix)[:,:n] for k,x in self.buf.items()}

class Policy(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c=c
        a=c['model']; D=a['dim']; K=a['classes']; M=a['hidden']
        self.cond=c['loss']['strategy']!='none'
        self.init=nn.Parameter(torch.randn(2,D)*.02)
        self.role=nn.Parameter(torch.randn(4,D)*.02)
        self.obs=nn.Linear(6,D)
        self.act=nn.Linear(3,D)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(D,a['heads'],a['ff'],a['dropout'],'gelu',batch_first=True,norm_first=True) for _ in range(a['layers'])])
        self.register_buffer('block',torch.tensor([[0,0,0,0],[1,0,0,0],[1,1,0,0],[1,1,0,0]],dtype=torch.bool))
        self.norm=nn.LayerNorm(D)
        self.contact=nn.Linear(D,K)
        self.emb=nn.Embedding(K,a['edge_dim']) if self.cond else None
        self.register_buffer('freq',torch.pi*2**torch.arange(a['frequencies'],dtype=torch.float))
        width=3+2*D+2*len(self.freq)+(a['edge_dim'] if self.cond else 0)
        self.head=nn.Sequential(nn.Linear(width,M),nn.SiLU(),nn.Linear(M,M),nn.SiLU(),nn.Linear(M,2))
    def reset(self,n):
        return self.init.unsqueeze(0).expand(n,-1,-1)
    def advance(self,h,o,prev,valid):
        x=torch.cat((h,self.obs(o)[:,None],self.act(torch.cat((prev,valid.float()[:,None]),-1))[:,None]),1)+self.role
        for layer in self.layers:x=layer(x,src_mask=self.block if self.c['name']=='J_Hmix' else None)
        h=self.norm(x[:,:2])
        return h,self.contact(h[:,0]).float()
    def velocity(self,x,t,h,e=None):
        t=t.float().reshape(-1,1)
        if self.c['name'] in ('I_Hmix','J_Hmix'):h=torch.stack((torch.zeros_like(h[:,0]),h[:,1]),1)
        w=t*self.freq
        fields=[x.float(),t,torch.stack([w.sin(),w.cos()],-1).flatten(1),h.flatten(1)]
        if e is not None:fields.append(e)
        return self.head(torch.cat(fields,-1)).float()
    def modes(self,x,t,h):
        n=len(x);k=len(self.emb.weight)
        return self.velocity(x.repeat_interleave(k,0),t.repeat_interleave(k,0),h.repeat_interleave(k,0),self.emb.weight.repeat(n,1)).reshape(n,k,2)

def phase(t,f):
    return ((t-1)%f['H']).float().reshape(-1,1)/f['H'] if f['phase'] else torch.zeros_like(t,dtype=torch.float).reshape(-1,1)

def unroll(net,b,h,start,end,advance=None):
    f=net.c['flow']
    hs=[];ls=[]
    for i in range(start,end):
        hn,l=(advance or net.advance)(h,b['obs'][:,i],b['prev'][:,i],b['t'][:,i]>0)
        h=torch.where(b['real'][:,i,None,None],hn,h)
        hs.append(h);ls.append(l)
    seq=torch.stack(hs,1)
    # TBPTT blocks begin on cycle boundaries, except the initial bootstrap.
    if max(f['rd'],f['rm'])>1:
        t=torch.arange(start,end,device=h.device)
        reads=[]
        for i,r in enumerate((f['rd'],f['rm'])):
            idx=torch.where(t==0,t,t-(t-1)%r)-start
            reads.append(seq[:,:,i].index_select(1,idx))
        seq=torch.stack(reads,2)
    return h,seq,torch.stack(ls,1)

def targets(x,y,t,f,r=None,eps=None):
    g=phase(t,f)
    u=f['H']*(y.float()-x.float())
    if r is None:r=torch.rand_like(g)
    if eps is None:eps=torch.randn_like(x)
    tau=g+r/f['H']
    eta=f['sigma0']*torch.exp(-f['k']*tau)*eps
    return g,u,x.float()+r*(y-x).float()+eta,tau,u-f['k']*eta

def grid_joint(logits,vg,ug,s):
    err=(vg.float()-ug[:,None]).square().mean(-1)
    return logits.float().log_softmax(-1)-err/(s*s)

def mixture(logits,vg,vf,ug,uf,s,detach=True):
    joint=grid_joint(logits,vg,ug,s)
    resp=joint.softmax(-1)
    if detach:resp=resp.detach()
    return -s*s*joint.logsumexp(-1),(resp*(vf.float()-uf[:,None]).square().mean(-1)).sum(1),resp

def soft(net,l,edge,me):
    with torch.autocast('cuda',enabled=False):
        return torch.where(me[:,None],net.emb(edge.masked_fill(~me,0)),l.float().softmax(-1).detach()@net.emb.weight.float())

def objective(net,b,h,logits,detail=None):
    c=net.c; f=c['flow']; opt=c['loss']
    ma=b['ma']&b['real']; me=b['me']&b['real']
    zero=logits.sum()*0
    ce=F.cross_entropy(logits[me].float(),b['edge'][me],reduction='sum') if opt['edge_weight'] else zero
    x,y,t,l,h,edge,ok=[v[ma] for v in (b['prev'],b['y'],b['t'],logits,h,b['edge'],me)]
    g,u=phase(t,f),f['H']*(y-x)
    if opt['alpha']:g,u,xf,tf,uf=targets(x,y,t,f)
    mix=opt['strategy']=='marginalize'
    idx=ok if mix else slice(None)
    e=None
    if mix:e=net.emb(edge[ok])
    elif net.cond:e=soft(net,l,edge,ok)
    vg=net.velocity(x[idx],g[idx],h[idx],e)
    lg=(vg-u[idx]).square().sum()*.5
    lf=zero
    if opt['alpha']:
        vf=net.velocity(xf[idx],tf[idx],h[idx],e)
        lf=(vf-uf[idx]).square().sum()*.5
    known_lg=lg
    if mix:
        z=~ok
        modes=net.modes(x[z],g[z],h[z])
        scale=opt['sigma_velocity']
        if opt['alpha']:
            a,bf,_=mixture(l[z],modes,net.modes(xf[z],tf[z],h[z]),u[z],uf[z],scale,opt['detach_responsibility'])
            lf=lf+bf.sum()
        else:
            a=-scale**2*grid_joint(l[z],modes,u[z],scale).logsumexp(-1)
        lg=lg+a.sum()
    if detail is not None:
        with torch.no_grad():
            known=known_lg if mix else (vg[ok]-u[ok]).square().sum()*.5
            missing=a.sum() if mix else (vg[~ok]-u[~ok]).square().sum()*.5
            hits=(logits[me].argmax(-1)==b['edge'][me]).sum()
            detail.add_(torch.stack([known,missing,ok.sum(),(~ok).sum(),hits]))
    na=ma.sum();ne=me.sum()
    loss=((1-opt['alpha'])*lg+opt['alpha']*lf)/na.clamp_min(1)+opt['edge_weight']*ce/ne.clamp_min(1)
    return loss,torch.stack([lg,lf,ce,na,ne]).detach()

def metrics(c,tot):
    lg,lf,ce,na,ne=tot.tolist()
    lg/=max(na,1);lf/=max(na,1);ce/=max(ne,1)
    o=c['loss']
    return dict(grid=lg,flow=lf,ce=ce,total=(1-o['alpha'])*lg+o['alpha']*lf+o['edge_weight']*ce,actions=int(na),edges=int(ne))
