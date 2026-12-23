import json
from pathlib import Path
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .online import features
from src.geometry import world,GOAL
from PIL import Image,ImageDraw,ImageFont
from matplotlib import font_manager
import imageio_ffmpeg as ff

def curves(root):
    train,val=[list(map(json.loads,(root/k).read_text().splitlines())) for k in ('train.jsonl','validation.jsonl')]
    n=min(len(train),len(val))
    f,ax=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for a,k in zip(ax.flat,['grid','flow','ce']):
        for z,label in [(train,'Train'),(val,'Validation')]:
            a.plot([r['epoch'] for r in z[:n]],[r[k] for r in z[:n]],label=label)
        a.set_title(k.upper());a.legend()
    ax[1,1].plot([r['epoch'] for r in val],[r['groups']['all']['px'] for r in val],label='Predicted')
    if 'oracle' in val[0]['groups']['all']:ax[1,1].plot([r['epoch'] for r in val],[r['groups']['all']['oracle'] for r in val],label='Oracle (joint subset)')
    ax[1,1].set_title('Action error (px)');ax[1,1].legend()
    f.savefig(root/'plots/curves.png',dpi=140);plt.close(f)

def posterior(path,out):
    a=np.load(path);z=a['ma']&~a['me']
    f,ax=plt.subplots(2,1,figsize=(11,4),layout='constrained')
    for k,title,w in [('p','Prior',ax[0]),('r','Posterior',ax[1])]:
        w.imshow(a[k][z][:200].T,aspect='auto',cmap='inferno',vmin=0,vmax=1)
        w.set(yticks=range(8),yticklabels=range(1,9),title=title+' / first 200 missing-label decisions')
    f.savefig(out,dpi=140);plt.close(f)

def video(z,path,name,show_edge=True):
    font=ImageFont.truetype(font_manager.findfont('DejaVu Sans'),17)
    enc=ff.write_frames(str(path),(768,512),fps=10,codec='libx264',output_params=['-threads','2','-crf','17'])
    enc.send(None)
    for t,s in enumerate(z['obs']):
        im=Image.new('RGB',(768,512),'#f4f8fc');g=ImageDraw.Draw(im)
        g.rectangle((5,5,506,506),outline='#8395aa',width=2)
        v=world(s[2:])
        for poly,col in [(world(GOAL),'#a4e4ce'),(v,'#95a9c3')]:g.polygon(list(map(tuple,poly)),fill=col,outline='#354558')
        k=z['edge'][t]
        if show_edge:g.line(list(map(tuple,v[[k,(k+1)%8]])),fill='#144ddd',width=6)
        x,y=s[:2];g.ellipse((x-15,y-15,x+15,y+15),outline='#192b41',width=3)
        g.line(list(map(tuple,z['action'][:t+1])),fill='#ad7497',width=2)
        x,y=z['action'][t]
        for dx,dy in [(8,0),(0,8)]:g.line((x-dx,y-dy,x+dx,y+dy),fill='#e45115',width=4)
        for i,text in enumerate([name,f"Step {t}     Phase {z['phase'][t]}",f"Reward {z['reward'][t]:.3f}",f"Predicted E{k+1}" if show_edge else 'No edge supervision']):
            g.text((530,25+36*i),text,font=font,fill='#172e47')
        if show_edge:
            for i,p in enumerate(z['prob'][t]):
                g.text((530,204+33*i),f'E{i+1}',font=font,fill='#192b41')
                g.rectangle((565,209+33*i,565+170*p,221+33*i),fill='#144ddd' if i==k else '#8599aa')
        enc.send(im.tobytes())
    enc.close()
    assert ff.count_frames_and_secs(str(path))[0]==len(z['obs'])

@torch.inference_mode()
def intervene(net,stats,traces,out):
    # Enumerate only for offline diagnostics. Use the exact cached memory.
    rows=[(s,t) for s,z in traces.items() for t in range(1,len(z['obs']))]
    def get(k,offset=0):return torch.tensor(np.array([traces[s][k][t+offset] for s,t in rows]),device=net.init.device,dtype=torch.float)
    a=get('action',-1);p=get('prob');h=get('memory')
    sd=torch.tensor(stats['action']['std'],device=a.device);mu=torch.tensor(stats['action']['mean'],device=a.device)
    H=net.c['flow']['H'];v=net.modes((a-mu)/sd,get('phase')/H,h)
    dm=(p*((v-(v*p[...,None]).sum(1,keepdim=True))**2).sum(-1)).sum(1)
    cand=(a[:,None]+v*sd/H).clamp(0,512)
    entropy=-(p*p.clamp_min(1e-20).log()).sum(1)
    pick=(entropy*dm.sqrt()).argmax().item()
    np.savez_compressed(out.with_suffix('.npz'),rows=rows,dmode=dm.cpu(),v=v.cpu(),actions=cand.cpu(),probs=p.cpu())
    s,t=rows[pick];z=traces[s];st=z['obs'][t];vtx=world(st[2:])
    f,(ax,bx)=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    ax.fill(*world(GOAL).T,color='#aae2be');ax.fill(*vtx.T,color='#b9c7d8')
    ax.add_patch(plt.Circle(st[:2],15,fill=False));ax.set(xlim=(0,512),ylim=(512,0),aspect='equal',title=f'Seed {s}  /  step {t}')
    colors=plt.cm.tab10(np.arange(8))
    for k,xy in enumerate((vtx+np.roll(vtx,-1,0))/2):ax.text(*xy,str(k+1),color=colors[k],weight='bold')
    x=a[pick].cpu().numpy()
    for k,y in enumerate(cand[pick].cpu().numpy()):
        ax.annotate('',xy=y,xytext=x,arrowprops=dict(arrowstyle='->',color=colors[k]))
        bx.annotate('',xy=y-x,xytext=(0,0),arrowprops=dict(arrowstyle='->',color=colors[k],lw=3 if k==z['edge'][t] else 1.5))
        bx.scatter(*(y-x),color=colors[k],label=f'E{k+1}  {p[pick,k].item():.2f}')
    bx.scatter(*(z['action'][t]-x),c='black',marker='x',s=75,label='Sent')
    bx.scatter(0,0,color='#333333',marker='+',s=65)
    bx.margins(.12)
    bx.set(title=f"Action change (px)  /  selected E{z['edge'][t]+1}",aspect='equal');bx.invert_yaxis();bx.legend(fontsize=8,loc='upper left',bbox_to_anchor=(1.02,1))
    f.savefig(out,dpi=140);plt.close(f)
    return dict(mean_dmode=dm.mean().item(),chosen=[int(s),int(t)])
